"""固定 DAG 的持久化任务状态机与租约协调服务。"""
from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager, contextmanager, suppress
from datetime import datetime, timezone
from graphlib import TopologicalSorter
import json
import math
from pathlib import Path
import sqlite3
import os
from telemetry import Recorder, RequestObserver, monitor_loop
import time
import uuid

from fastapi import FastAPI
from fastapi.responses import JSONResponse, Response
import uvicorn


WORKFLOW = {
    "prepare": {"kind": "prepare", "deps": []},
    "analyze_a": {"kind": "analyze", "deps": ["prepare"]},
    "analyze_b": {"kind": "analyze", "deps": ["prepare"]},
    "summarize": {"kind": "summarize", "deps": ["analyze_a", "analyze_b"]},
    "archive": {"kind": "archive", "deps": ["summarize"]},
}
COORDINATOR_SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks (
 task_id TEXT PRIMARY KEY, experiment_id TEXT,
 status TEXT NOT NULL CHECK(status IN ('RUNNING','SUCCEEDED','FAILED')),
 input_json TEXT NOT NULL, result_json TEXT, created_at TEXT NOT NULL, finished_at TEXT
);
CREATE TABLE IF NOT EXISTS steps (
 task_id TEXT REFERENCES tasks(task_id), step_id TEXT, kind TEXT NOT NULL,
 status TEXT NOT NULL CHECK(status IN ('PENDING','READY','RUNNING','SUCCEEDED','FAILED','BLOCKED')),
 input_json TEXT, output_json TEXT, owner TEXT, epoch INTEGER NOT NULL DEFAULT 0,
 lease_until_ns INTEGER, attempts INTEGER NOT NULL DEFAULT 0,
 max_retries INTEGER NOT NULL, available_at_ns INTEGER, last_error TEXT,
 PRIMARY KEY(task_id,step_id)
);
CREATE TABLE IF NOT EXISTS events (
 seq INTEGER PRIMARY KEY AUTOINCREMENT, task_id TEXT NOT NULL, step_id TEXT,
 epoch INTEGER, kind TEXT NOT NULL, at_utc TEXT NOT NULL,
 at_mono_ns INTEGER NOT NULL, details_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS steps_ready ON steps(status,kind);
CREATE INDEX IF NOT EXISTS task_experiments ON tasks(experiment_id);
CREATE INDEX IF NOT EXISTS task_events ON events(task_id,seq);
"""


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} 必须是非空字符串")
    return value


def integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} 必须是 >= {minimum} 的整数")
    return value


def finite_number(value, name, allow_zero=False):
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise ValueError(f"{name} 必须是有限数值")
    if not math.isfinite(value) or (value < 0 if allow_zero else value <= 0):
        raise ValueError(f"{name} 超出有效范围")
    return float(value)


def open_db(path):
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    options = {"isolation_level": None, "timeout": 5}
    if hasattr(sqlite3, "LEGACY_TRANSACTION_CONTROL"):
        options["autocommit"] = sqlite3.LEGACY_TRANSACTION_CONTROL
    db = sqlite3.connect(str(path), **options)
    db.row_factory = sqlite3.Row
    for pragma in ("journal_mode=WAL", "foreign_keys=ON", "busy_timeout=5000", "synchronous=FULL"):
        db.execute(f"PRAGMA {pragma}")
    return db


@contextmanager
def transaction(db, recorder=None):
    cursor = db.cursor()
    started = time.monotonic_ns()
    acquired = finished_body = ended = started
    outcome = "ok"
    try:
        cursor.execute("BEGIN IMMEDIATE")
        acquired = time.monotonic_ns()
        try:
            yield cursor
            finished_body = time.monotonic_ns()
            db.execute("COMMIT")
        except BaseException:
            finished_body = time.monotonic_ns()
            if db.in_transaction:
                db.execute("ROLLBACK")
            raise
    except BaseException as exc:
        outcome = type(exc).__name__
        if acquired == started:
            acquired = finished_body = time.monotonic_ns()
        raise
    finally:
        ended = time.monotonic_ns()
        cursor.close()
        if recorder:
            recorder.record("transaction", started, ended, status=outcome,
                            detail={"begin_wait_ms": (acquired-started)/1e6,
                                    "body_ms": (finished_body-acquired)/1e6,
                                    "commit_or_rollback_ms": (ended-finished_body)/1e6})


def error(code, message):
    return {"code": code, "message": message}


def respond(function, *args, status=200, **kwargs):
    """在业务事务结束后转换错误，使拒绝事件得到提交。"""
    try:
        result = function(*args, **kwargs)
    except (ValueError, TypeError) as exc:
        return JSONResponse(error("INVALID_INPUT", str(exc)), status_code=422)
    if isinstance(result, dict) and "code" in result:
        code = {"NOT_FOUND": 404, "LEASE_LOST": 409, "PAYLOAD_CONFLICT": 409,
                "INVALID_INPUT": 422, "TOOL_TEMPORARY_FAILURE": 503}.get(result["code"], 500)
        return JSONResponse(result, status_code=code)
    return Response(status_code=204) if result is None else JSONResponse(result, status_code=status)


class Runtime:
    def __init__(self, db_path, lease_ttl, retry_delay=0, max_retries=2,
                 unsafe_submit=False, restart_baseline=False):
        self.lease_ttl = finite_number(lease_ttl, "lease_ttl")
        self.retry_delay = finite_number(retry_delay, "retry_delay", True)
        self.max_retries = integer(max_retries, "max_retries")
        self.unsafe_submit, self.restart_baseline = unsafe_submit, restart_baseline
        TopologicalSorter({key: val["deps"] for key, val in WORKFLOW.items()}).prepare()
        self.db = open_db(db_path)
        self.db.executescript(COORDINATOR_SCHEMA)
        self.telemetry = Recorder.from_env("coordinator")
        self.renew_stats = {"requests": 0, "success": 0, "rejected": 0, "processing_ns": 0}

    def _tx(self):
        return transaction(self.db, self.telemetry)

    def _emit(self, cursor, kind, task_id, step_id=None, epoch=None, **details):
        cursor.execute("INSERT INTO events(task_id,step_id,epoch,kind,at_utc,at_mono_ns,details_json) "
                       "VALUES (?,?,?,?,?,?,?)", (task_id, step_id, epoch, kind, utcnow(),
                                                  time.monotonic_ns(), encode(details)))

    def create_task(self, request):
        source = request.get("input", {})
        if not isinstance(source, dict):
            raise ValueError("input 必须是 JSON 对象")
        encode(source)
        if "subject" in source:
            text(source["subject"], "subject")
        if "documents" in source:
            documents = source["documents"]
            if not isinstance(documents, list) or not documents:
                raise ValueError("documents 必须是非空字符串列表")
            for document in documents:
                text(document, "document")
        finite_number(source.get("duration", .15), "duration", True)
        durations = source.get("durations", {})
        if not isinstance(durations, dict) or any(key not in WORKFLOW for key in durations):
            raise ValueError("durations 必须使用已知步骤名称")
        for value in durations.values():
            finite_number(value, "duration", True)
        experiment_id = request.get("experiment_id")
        if experiment_id is not None:
            text(experiment_id, "experiment_id")
        if "max_compute_claims" in source:
            integer(source["max_compute_claims"], "max_compute_claims", 1)
        task_id = str(uuid.uuid4())
        with self._tx() as cur:
            cur.execute("INSERT INTO tasks(task_id,experiment_id,status,input_json,created_at) "
                        "VALUES (?,?,'RUNNING',?,?)", (task_id, experiment_id, encode(source), utcnow()))
            for step_id, spec in WORKFLOW.items():
                cur.execute("INSERT INTO steps(task_id,step_id,kind,status,max_retries) "
                            "VALUES (?,?,?,'PENDING',?)", (task_id, step_id, spec["kind"], self.max_retries))
            self._emit(cur, "TASK_CREATED", task_id)
            self._advance(cur, task_id, time.monotonic_ns())
        return {"task_id": task_id, "status": "RUNNING"}

    def _advance(self, cur, task_id, now_ns):
        task = cur.execute("SELECT * FROM tasks WHERE task_id=?", (task_id,)).fetchone()
        if task["status"] != "RUNNING":
            return
        steps = {s["step_id"]: s for s in cur.execute("SELECT * FROM steps WHERE task_id=?", (task_id,))}
        source = json.loads(task["input_json"])
        for step_id, spec in WORKFLOW.items():
            step = steps[step_id]
            if step["status"] != "PENDING" or not all(steps[d]["status"] == "SUCCEEDED" for d in spec["deps"]):
                continue
            deps = {d: json.loads(steps[d]["output_json"]) for d in spec["deps"]}
            data = {"subject": source.get("subject", "分布式多智能体协作"), "deps": deps,
                    "duration": source.get("durations", {}).get(step_id, source.get("duration", .15)),
                    "step_id": step_id}
            if step_id == "prepare" and "documents" in source:
                data["documents"] = source["documents"]
            if step_id == "archive":
                data = {"report": deps["summarize"]["report"], "duration": 0}
            cur.execute("UPDATE steps SET status='READY',input_json=?,available_at_ns=? "
                        "WHERE task_id=? AND step_id=?", (encode(data), now_ns, task_id, step_id))
            self._emit(cur, "STEP_READY", task_id, step_id)
        if all(s["status"] == "SUCCEEDED" for s in steps.values()):
            cur.execute("UPDATE tasks SET status='SUCCEEDED',result_json=?,finished_at=? WHERE task_id=?",
                        (steps["archive"]["output_json"], utcnow(), task_id))
            self._emit(cur, "TASK_SUCCEEDED", task_id)

    def claim(self, agent_id, capabilities):
        text(agent_id, "agent_id")
        if not isinstance(capabilities, list) or not capabilities:
            raise ValueError("capabilities 必须是非空列表")
        capabilities = list(dict.fromkeys(text(c, "capability") for c in capabilities))
        with self._tx() as cur:
            now = time.monotonic_ns()
            marks = ",".join("?" for _ in capabilities)
            step = cur.execute(f"SELECT s.*,t.experiment_id,t.input_json AS task_input_json FROM steps s JOIN tasks t USING(task_id) "
                               f"WHERE t.status='RUNNING' AND s.status='READY' AND s.kind IN ({marks}) "
                               "AND s.available_at_ns<=? ORDER BY t.created_at,s.rowid LIMIT 1",
                               (*capabilities, now)).fetchone()
            if step is None:
                return None
            budget = json.loads(step["task_input_json"]).get("max_compute_claims")
            if budget is not None and step["kind"] != "archive":
                condition, value = ("t.experiment_id=?", step["experiment_id"]) if step["experiment_id"] else ("e.task_id=?", step["task_id"])
                used = cur.execute("SELECT COUNT(*) FROM events e JOIN tasks t USING(task_id) "
                                   "WHERE e.kind='STEP_CLAIMED' AND e.step_id!='archive' AND " + condition, (value,)).fetchone()[0]
                if used >= budget:
                    self._fail_task(cur, step["task_id"], "ATTEMPT_BUDGET_EXHAUSTED")
                    return None
            cur.execute("UPDATE steps SET status='RUNNING',owner=?,epoch=epoch+1,attempts=attempts+1,"
                        "lease_until_ns=? WHERE task_id=? AND step_id=? AND status='READY'",
                        (agent_id, now + int(self.lease_ttl * 1e9), step["task_id"], step["step_id"]))
            epoch = step["epoch"] + 1
            self._emit(cur, "STEP_CLAIMED", step["task_id"], step["step_id"], epoch, owner=agent_id)
            return {"task_id": step["task_id"], "step_id": step["step_id"], "kind": step["kind"],
                    "input": json.loads(step["input_json"]), "epoch": epoch,
                    "lease_ttl_seconds": self.lease_ttl}

    def _check_lease(self, step, agent_id, epoch, now_ns):
        return (step["status"] == "RUNNING" and step["owner"] == agent_id and
                step["epoch"] == epoch and step["lease_until_ns"] > now_ns)

    def _lookup(self, cur, task_id, step_id, agent_id, epoch):
        text(task_id, "task_id"); text(step_id, "step_id"); text(agent_id, "agent_id")
        integer(epoch, "epoch")
        step = cur.execute("SELECT s.*,t.status AS task_status FROM steps s JOIN tasks t USING(task_id) "
                           "WHERE task_id=? AND step_id=?", (task_id, step_id)).fetchone()
        return step

    def _reject(self, cur, step, agent_id, epoch, operation):
        self._emit(cur, "STALE_REJECTED", step["task_id"], step["step_id"], epoch,
                   owner=agent_id, current_epoch=step["epoch"], operation=operation)
        return error("LEASE_LOST", "执行权已失效")

    def renew(self, task_id, step_id, agent_id, epoch):
        started = time.monotonic_ns()
        self.renew_stats["requests"] += 1
        try:
            with self._tx() as cur:
                step = self._lookup(cur, task_id, step_id, agent_id, epoch)
                now = time.monotonic_ns()
                if step is None:
                    self.renew_stats["rejected"] += 1
                    return error("NOT_FOUND", "步骤不存在")
                if step["task_status"] != "RUNNING" or not self._check_lease(step, agent_id, epoch, now):
                    self.renew_stats["rejected"] += 1
                    return self._reject(cur, step, agent_id, epoch, "renew")
                cur.execute("UPDATE steps SET lease_until_ns=? WHERE task_id=? AND step_id=?",
                            (now + int(self.lease_ttl * 1e9), task_id, step_id))
                self.renew_stats["success"] += 1
                return {"renewed": True}
        finally:
            self.renew_stats["processing_ns"] += time.monotonic_ns() - started

    def submit_result(self, task_id, step_id, agent_id, epoch, output):
        if not isinstance(output, dict):
            raise ValueError("output 必须是 JSON 对象")
        output_json = encode(output)
        if step_id == "summarize" and not isinstance(output.get("report"), dict):
            raise ValueError("summarize 输出必须包含 report 对象")
        with self._tx() as cur:
            step = self._lookup(cur, task_id, step_id, agent_id, epoch)
            if step is None:
                return error("NOT_FOUND", "步骤不存在")
            if (step["status"] == "SUCCEEDED" and step["owner"] == agent_id and
                    step["epoch"] == epoch and step["output_json"] == output_json):
                return {"already_committed": True}
            valid = self._check_lease(step, agent_id, epoch, time.monotonic_ns())
            if step["task_status"] != "RUNNING" or step["status"] != "RUNNING" or (not valid and not self.unsafe_submit):
                return self._reject(cur, step, agent_id, epoch, "result")
            if not valid:
                self._emit(cur, "STALE_ACCEPTED", task_id, step_id, epoch,
                           current_epoch=step["epoch"], owner=agent_id)
            cur.execute("UPDATE steps SET status='SUCCEEDED',output_json=?,lease_until_ns=NULL "
                        "WHERE task_id=? AND step_id=? AND status='RUNNING'", (output_json, task_id, step_id))
            self._emit(cur, "STEP_SUCCEEDED", task_id, step_id, epoch, owner=agent_id)
            self._advance(cur, task_id, time.monotonic_ns())
            return {"already_committed": False}

    def _fail_task(self, cur, task_id, reason):
        changed = cur.execute("UPDATE tasks SET status='FAILED',finished_at=? "
                              "WHERE task_id=? AND status='RUNNING'", (utcnow(), task_id)).rowcount
        if not changed:
            return
        cur.execute("UPDATE steps SET status='BLOCKED',epoch=epoch+1,owner=NULL,lease_until_ns=NULL "
                    "WHERE task_id=? AND status IN ('PENDING','READY','RUNNING')", (task_id,))
        self._emit(cur, "TASK_FAILED", task_id, reason=reason)

    def _retry_or_fail(self, cur, step, reason, now_ns, retryable=True):
        allowed = retryable and step["attempts"] < 1 + step["max_retries"]
        if self.restart_baseline and reason == "LEASE_EXPIRED":
            allowed = False
        cur.execute("UPDATE steps SET status=?,epoch=epoch+1,owner=NULL,lease_until_ns=NULL,"
                    "available_at_ns=?,last_error=? WHERE task_id=? AND step_id=?",
                    ("READY" if allowed else "FAILED", now_ns + int(self.retry_delay * 1e9),
                     reason, step["task_id"], step["step_id"]))
        self._emit(cur, "STEP_RETRY" if allowed else "STEP_FAILED", step["task_id"],
                   step["step_id"], step["epoch"] + 1, reason=reason)
        if not allowed:
            self._fail_task(cur, step["task_id"], reason)

    def fail_step(self, task_id, step_id, agent_id, epoch, error_message, retryable):
        text(error_message, "error")
        if not isinstance(retryable, bool):
            raise ValueError("retryable 必须是布尔值")
        with self._tx() as cur:
            step = self._lookup(cur, task_id, step_id, agent_id, epoch)
            if step is None:
                return error("NOT_FOUND", "步骤不存在")
            now = time.monotonic_ns()
            if step["task_status"] != "RUNNING" or not self._check_lease(step, agent_id, epoch, now):
                return self._reject(cur, step, agent_id, epoch, "failure")
            self._retry_or_fail(cur, step, error_message, now, retryable)
            return {"recorded": True}

    def reap_expired(self):
        count = 0
        with self._tx() as cur:
            now = time.monotonic_ns()
            candidates = list(cur.execute("SELECT task_id,step_id FROM steps WHERE status='RUNNING' AND lease_until_ns<=?", (now,)))
            for item in candidates:
                step = cur.execute("SELECT s.*,t.status AS task_status FROM steps s JOIN tasks t USING(task_id) "
                                   "WHERE task_id=? AND step_id=?", tuple(item)).fetchone()
                if step["task_status"] != "RUNNING" or step["status"] != "RUNNING" or step["lease_until_ns"] > now:
                    continue
                self._emit(cur, "LEASE_EXPIRED", step["task_id"], step["step_id"], step["epoch"], owner=step["owner"])
                self._retry_or_fail(cur, step, "LEASE_EXPIRED", now)
                count += 1
        return count

    def recover_startup(self):
        count = 0
        with self._tx() as cur:
            now = time.monotonic_ns()
            active = [r[0] for r in cur.execute("SELECT task_id FROM tasks WHERE status='RUNNING'")]
            for task_id in active:
                for step in list(cur.execute("SELECT * FROM steps WHERE task_id=? AND status='RUNNING'", (task_id,))):
                    cur.execute("UPDATE steps SET status='READY',epoch=epoch+1,owner=NULL,lease_until_ns=NULL,"
                                "attempts=MAX(attempts-1,0),available_at_ns=? WHERE task_id=? AND step_id=?",
                                (now, task_id, step["step_id"]))
                    self._emit(cur, "COORDINATOR_RECOVERY", task_id, step["step_id"], step["epoch"] + 1,
                               attempts_before=step["attempts"], attempts_after=max(0, step["attempts"] - 1))
                    count += 1
                cur.execute("UPDATE steps SET available_at_ns=? WHERE task_id=? AND status='READY'", (now, task_id))
                self._advance(cur, task_id, now)
        return {"recovered_steps": count}

    def abort_task(self, task_id, reason):
        text(task_id, "task_id"); text(reason, "reason")
        with self._tx() as cur:
            if not cur.execute("SELECT 1 FROM tasks WHERE task_id=?", (task_id,)).fetchone():
                return error("NOT_FOUND", "任务不存在")
            self._fail_task(cur, task_id, reason)
        return {"status": self.task_view(task_id)["status"]}

    def task_view(self, task_id):
        text(task_id, "task_id")
        with self._tx() as cur:
            row = cur.execute("SELECT * FROM tasks WHERE task_id=?", (task_id,)).fetchone()
            if row is None:
                return error("NOT_FOUND", "任务不存在")
            result = dict(row)
            result["input"] = json.loads(result.pop("input_json"))
            result["result"] = json.loads(result.pop("result_json") or "null")
            result["steps"] = {}
            for row in cur.execute("SELECT * FROM steps WHERE task_id=?", (task_id,)):
                step = dict(row)
                step["input"] = json.loads(step.pop("input_json") or "null")
                step["output"] = json.loads(step.pop("output_json") or "null")
                step["deps"] = WORKFLOW[step["step_id"]]["deps"]
                result["steps"][step["step_id"]] = step
            return result

    def read_events(self, task_id=None, experiment_id=None, after_seq=0):
        integer(after_seq, "after_seq")
        if task_id is not None and experiment_id is not None:
            raise ValueError("只选择一种事件过滤条件")
        query = "SELECT e.* FROM events e JOIN tasks t USING(task_id) WHERE e.seq>?"
        params = [after_seq]
        for column, value in [("e.task_id", task_id), ("t.experiment_id", experiment_id)]:
            if value is not None:
                text(value, column); query += f" AND {column}=?"; params.append(value)
        rows = []
        for row in self.db.execute(query + " ORDER BY e.seq", params):
            event = dict(row); event["details"] = json.loads(event.pop("details_json")); rows.append(event)
        return rows

    def progress(self, after_seq=0, limit=2000, include_created=False):
        integer(after_seq, "after_seq")
        integer(limit, "limit", 1)
        if limit > 10000:
            raise ValueError("limit must not exceed 10000")
        kinds = "'TASK_CREATED','TASK_SUCCEEDED','TASK_FAILED'" if include_created else "'TASK_SUCCEEDED','TASK_FAILED'"
        return [dict(row) for row in self.db.execute(
            "SELECT e.seq,e.task_id,e.kind,e.at_mono_ns,t.experiment_id FROM events e JOIN tasks t USING(task_id) "
            f"WHERE e.seq>? AND e.kind IN ({kinds}) ORDER BY e.seq LIMIT ?", (after_seq, limit))]

    def stats(self):
        return dict(self.renew_stats)

    def close(self):
        self.db.close()
        if self.telemetry:
            self.telemetry.close()


async def reaper_loop(runtime, scan_interval):
    while True:
        await asyncio.sleep(scan_interval)
        runtime.reap_expired()


def create_app(runtime, scan_interval=.1):
    finite_number(scan_interval, "scan_interval")

    @asynccontextmanager
    async def lifespan(app):
        runtime.recover_startup()
        task = asyncio.create_task(reaper_loop(runtime, scan_interval))
        app.state.reaper = task
        monitor = asyncio.create_task(monitor_loop(runtime.telemetry)) if runtime.telemetry else None
        try:
            yield
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
            if monitor:
                monitor.cancel()
                await asyncio.gather(monitor, return_exceptions=True)
            runtime.close()

    app = FastAPI(title="多 Agent 可靠执行协调器", lifespan=lifespan)

    @app.get("/health")
    async def health():
        ready = not app.state.reaper.done()
        return JSONResponse({"ready": ready}, status_code=200 if ready else 503)

    @app.post("/tasks")
    async def create(body: dict):
        return respond(runtime.create_task, body, status=201)

    @app.get("/tasks/{task_id}")
    async def view(task_id: str):
        return respond(runtime.task_view, task_id)

    @app.post("/tasks/{task_id}/abort")
    async def abort(task_id: str, body: dict):
        return respond(runtime.abort_task, task_id, body.get("reason", "controller_abort"))

    @app.get("/events")
    async def events(task_id: str | None = None, experiment_id: str | None = None, after_seq: int = 0):
        return respond(runtime.read_events, task_id, experiment_id, after_seq)

    @app.get("/progress")
    async def progress(after_seq: int = 0, limit: int = 2000, include_created: bool = False):
        return respond(runtime.progress, after_seq, limit, include_created)

    @app.get("/stats")
    async def stats():
        return runtime.stats()

    @app.post("/claim")
    async def claim(body: dict):
        return respond(runtime.claim, body.get("agent_id"), body.get("capabilities"))

    @app.post("/renew")
    async def renew(body: dict):
        return respond(runtime.renew, *(body.get(k) for k in ("task_id", "step_id", "agent_id", "epoch")))

    @app.post("/result")
    async def result(body: dict):
        return respond(runtime.submit_result, *(body.get(k) for k in ("task_id", "step_id", "agent_id", "epoch", "output")))

    @app.post("/failure")
    async def failure(body: dict):
        return respond(runtime.fail_step, *(body.get(k) for k in ("task_id", "step_id", "agent_id", "epoch", "error", "retryable")))

    if runtime.telemetry:
        app.add_middleware(RequestObserver, recorder=runtime.telemetry)
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default="output/demo/coordinator.db")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--lease-ttl", type=float, default=5)
    parser.add_argument("--scan-interval", type=float, default=.1)
    parser.add_argument("--retry-delay", type=float, default=0)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--unsafe-submit", action="store_true")
    parser.add_argument("--restart-baseline", action="store_true")
    args = parser.parse_args()
    runtime = Runtime(args.db, args.lease_ttl, args.retry_delay, args.max_retries,
                      args.unsafe_submit, args.restart_baseline)
    uvicorn.run(create_app(runtime, args.scan_interval), host=args.host, port=args.port,
                workers=1, log_level="warning", access_log=False)


if __name__ == "__main__":
    main()

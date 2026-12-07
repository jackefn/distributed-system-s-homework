"""事务级去重与 Fencing 的独立报告归档工具。"""
from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager
import hashlib
import json
import random
import os
from telemetry import Recorder, RequestObserver, monitor_loop

from fastapi import FastAPI
import uvicorn

from coordinator import encode, error, finite_number, integer, open_db, respond, text, transaction, utcnow


TOOL_SCHEMA = """
CREATE TABLE IF NOT EXISTS tool_calls (
 logical_call_id TEXT PRIMARY KEY, task_id TEXT NOT NULL, step_id TEXT NOT NULL,
 payload_hash TEXT NOT NULL, max_epoch INTEGER NOT NULL, response_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS reports (
 report_id INTEGER PRIMARY KEY AUTOINCREMENT, logical_call_id TEXT NOT NULL,
 payload_hash TEXT NOT NULL, report_json TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS tool_events (
 seq INTEGER PRIMARY KEY AUTOINCREMENT, logical_call_id TEXT NOT NULL,
 task_id TEXT NOT NULL, epoch INTEGER NOT NULL, kind TEXT NOT NULL,
 at_utc TEXT NOT NULL, details_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS reports_call ON reports(logical_call_id);
CREATE INDEX IF NOT EXISTS tool_event_task ON tool_events(task_id,seq);
"""


class ToolStore:
    def __init__(self, db_path, dedup=True, fencing=True):
        self.db = open_db(db_path)
        self.db.executescript(TOOL_SCHEMA)
        self.dedup, self.fencing = dedup, fencing
        self.telemetry = Recorder.from_env("tool")

    def apply(self, call):
        task_id = text(call.get("task_id"), "task_id")
        step_id = text(call.get("step_id"), "step_id")
        call_id = text(call.get("logical_call_id"), "logical_call_id")
        epoch = integer(call.get("epoch"), "epoch")
        if step_id != "archive" or call_id != f"{task_id}:archive:archive_report:0":
            raise ValueError("归档调用 ID 与任务/步骤不一致")
        report = call.get("report")
        if not isinstance(report, dict):
            raise ValueError("report 必须是 JSON 对象")
        report_json = encode(report)
        digest = hashlib.sha256(report_json.encode("utf-8")).hexdigest()
        with transaction(self.db, self.telemetry) as cur:
            previous = cur.execute("SELECT * FROM tool_calls WHERE logical_call_id=?", (call_id,)).fetchone()
            if previous and self.fencing and epoch < previous["max_epoch"]:
                kind, result = "STALE_TOOL_REJECTED", error("LEASE_LOST", "工具已见到更新的执行代次")
            elif previous and digest != previous["payload_hash"]:
                kind, result = "PAYLOAD_CONFLICT", error("PAYLOAD_CONFLICT", "同一调用 ID 的报告内容已变化")
            elif previous and self.dedup:
                cur.execute("UPDATE tool_calls SET max_epoch=MAX(max_epoch,?) WHERE logical_call_id=?", (epoch, call_id))
                kind = "DEDUP_HIT"
                result = {"result": json.loads(previous["response_json"]), "dedup_hit": True}
            else:
                cur.execute("INSERT INTO reports(logical_call_id,payload_hash,report_json,created_at) VALUES (?,?,?,?)",
                            (call_id, digest, report_json, utcnow()))
                business = {"report_id": cur.lastrowid, "payload_hash": digest}
                cur.execute("INSERT INTO tool_calls(logical_call_id,task_id,step_id,payload_hash,max_epoch,response_json) "
                            "VALUES (?,?,?,?,?,?) ON CONFLICT(logical_call_id) DO UPDATE SET "
                            "max_epoch=MAX(tool_calls.max_epoch,excluded.max_epoch),response_json=excluded.response_json",
                            (call_id, task_id, step_id, digest, epoch, encode(business)))
                kind, result = "EFFECT_COMMITTED", {"result": business, "dedup_hit": False}
            cur.execute("INSERT INTO tool_events(logical_call_id,task_id,epoch,kind,at_utc,details_json) "
                        "VALUES (?,?,?,?,?,?)", (call_id, task_id, epoch, kind, utcnow(),
                                               encode({"payload_hash": digest, "result": result})))
            return result

    def snapshot(self, task_ids=None, after_seq=0):
        integer(after_seq, "after_seq")
        if task_ids is not None:
            if not isinstance(task_ids, list) or not task_ids:
                raise ValueError("task_ids 必须是非空列表")
            for task_id in task_ids:
                text(task_id, "task_id")
        where = "" if task_ids is None else " WHERE task_id IN (" + ",".join("?" for _ in task_ids) + ")"
        params = task_ids or []
        with transaction(self.db, self.telemetry) as cur:
            calls = [dict(row) for row in cur.execute("SELECT * FROM tool_calls" + where, params)]
            reports = [dict(row) for row in cur.execute(
                "SELECT r.* FROM reports r JOIN tool_calls c USING(logical_call_id)" + where + " ORDER BY r.report_id", params)]
            event_where = " WHERE seq>?" if task_ids is None else where + " AND seq>?"
            events = [dict(row) for row in cur.execute("SELECT * FROM tool_events" + event_where + " ORDER BY seq", (*params, after_seq))]
        for row in events:
            row["details"] = json.loads(row.pop("details_json"))
        for row in reports:
            row["report"] = json.loads(row.pop("report_json"))
        for row in calls:
            row["response"] = json.loads(row.pop("response_json"))
        return {"calls": calls, "reports": reports, "events": events}

    def close(self):
        self.db.close()
        if self.telemetry:
            self.telemetry.close()


def create_app(store, response_delay=1.5, drop_response_rate=0.0, seed=0):
    finite_number(response_delay, "response_delay", True)
    finite_number(drop_response_rate, "drop_response_rate", True)
    if drop_response_rate > 1:
        raise ValueError("drop_response_rate 必须在 0 到 1 之间")
    rng, seen = random.Random(seed), set()

    @asynccontextmanager
    async def lifespan(app):
        monitor = asyncio.create_task(monitor_loop(store.telemetry)) if store.telemetry else None
        try:
            yield
        finally:
            if monitor:
                monitor.cancel()
                await asyncio.gather(monitor, return_exceptions=True)
            store.close()

    app = FastAPI(title="幂等报告工具", lifespan=lifespan)

    @app.get("/health")
    async def health():
        return {"ready": True}

    @app.post("/apply")
    async def apply(body: dict):
        response = respond(store.apply, body)
        if response.status_code == 200:
            call_id = body["logical_call_id"]
            if call_id not in seen:
                seen.add(call_id)
                if rng.random() < drop_response_rate:
                    await asyncio.sleep(response_delay)
        return response

    @app.get("/snapshot")
    async def snapshot(task_ids: str | None = None, after_seq: int = 0):
        return respond(store.snapshot, None if task_ids is None else task_ids.split(","), after_seq)

    if store.telemetry:
        app.add_middleware(RequestObserver, recorder=store.telemetry)
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default="output/demo/tool.db")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--no-dedup", action="store_true")
    parser.add_argument("--no-fencing", action="store_true")
    parser.add_argument("--response-delay", type=float, default=1.5)
    parser.add_argument("--drop-response-rate", type=float, default=0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    store = ToolStore(args.db, not args.no_dedup, not args.no_fencing)
    uvicorn.run(create_app(store, args.response_delay, args.drop_response_rate, args.seed),
                host=args.host, port=args.port, workers=1, log_level="warning", access_log=False)


if __name__ == "__main__":
    main()

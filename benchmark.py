"""Concurrent HTTP experiments; each logical Agent has its own identity and single slot."""
from __future__ import annotations
import argparse
import asyncio
from contextlib import suppress
import csv
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import signal
import shutil
import sqlite3
import subprocess
import sys
import time
import uuid

import httpx
from agent import AgentWorker
from coordinator import WORKFLOW
from experiments import start_services, stop_children
from telemetry import Recorder, monitor_loop

ROOT = Path(__file__).resolve().parent
CAPABILITIES = sorted({v["kind"] for v in WORKFLOW.values()})

def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")

def write_csv(path, rows):
    rows = list(rows)
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            writer.writeheader()
            writer.writerows(rows)

def environment():
    versions = {}
    for name in ("fastapi", "uvicorn", "httpx", "matplotlib"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {"python": sys.version, "executable": sys.executable, "platform": platform.platform(),
            "cpu_count": os.cpu_count(), "sqlite": sqlite3.sqlite_version, "packages": versions,
            "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.glob("*.py")},
            "time_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat()}

def percentile(values, q):
    if not values:
        return None
    values = sorted(values)
    index = (len(values)-1)*q
    lo, hi = math.floor(index), math.ceil(index)
    return values[lo] + (values[hi]-values[lo])*(index-lo)

def distribution(values):
    return {"n": len(values), "mean": sum(values)/len(values) if values else None,
            "p50": percentile(values, .5), "p95": percentile(values, .95),
            "p99": percentile(values, .99), "max": max(values) if values else None}

async def agent_host(config_path):
    cfg = json.loads(Path(config_path).read_text())
    recorder = Recorder(cfg["telemetry_dir"], "agent")
    workers = [AgentWorker(cfg["coordinator_url"], cfg["tool_url"], CAPABILITIES, 1,
                           renew_interval=cfg["renew_interval"], rpc_timeout=cfg["rpc_timeout"],
                           tool_timeout=cfg["tool_timeout"], poll_interval=cfg["poll_interval"],
                           recorder=recorder) for _ in range(cfg["count"])]
    running = [asyncio.create_task(w.run()) for w in workers]
    monitor = asyncio.create_task(monitor_loop(recorder))
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)
    write_json(cfg["manifest"], {"pid": os.getpid(), "agent_ids": [w.agent_id for w in workers],
                                "slots_per_agent": 1, "ready_ns": time.monotonic_ns()})
    stopper = asyncio.create_task(stop.wait())
    try:
        done, _ = await asyncio.wait([stopper, *running], return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            if task is not stopper:
                await task
                raise RuntimeError("Agent stopped unexpectedly")
    finally:
        stopper.cancel()
        for task in [*running, monitor]:
            task.cancel()
        await asyncio.gather(stopper, *running, monitor, return_exceptions=True)
        recorder.close()

def launch_host(directory, settings, handles, count, index):
    prefix = directory / f"host-{index}"
    cfg = {key: settings[key] for key in ("renew_interval", "rpc_timeout", "tool_timeout", "poll_interval")}
    cfg.update(count=count, coordinator_url=handles["coordinator"], tool_url=handles["tool"],
               telemetry_dir=str(directory/"telemetry"), manifest=str(prefix.with_suffix(".manifest.json")))
    write_json(prefix.with_suffix(".config.json"), cfg)
    log = prefix.with_suffix(".log").open("ab")
    process = subprocess.Popen([sys.executable, str(ROOT/"benchmark.py"), "_host",
                                str(prefix.with_suffix(".config.json"))], stdout=log, stderr=subprocess.STDOUT)
    return {"process": process, "log": log, "manifest": Path(cfg["manifest"]), "count": count}

def stop_hosts(hosts):
    for host in hosts:
        p = host["process"]
        if p.poll() is None:
            p.terminate()
    for host in hosts:
        p = host["process"]
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait(timeout=5)
        host["log"].close()

async def exercise(directory, cfg, handles, hosts):
    controller = Recorder(directory/"telemetry", "controller")
    base = handles["coordinator"]
    experiment_id = str(uuid.uuid4())
    submissions, active, terminals, faults = {}, set(), {}, []
    uncertain = {}
    seq = 0
    semaphore = asyncio.Semaphore(32)
    loop_started = time.monotonic_ns()
    window_start = loop_started + int(cfg["warmup"]*1e9)
    window_end = window_start + int(cfg["seconds"]*1e9)
    end_drain = window_end + int(cfg["drain_timeout"]*1e9)
    timeout_ids = []
    failed_hosts = set()
    ticks = []
    limits = httpx.Limits(max_connections=64, max_keepalive_connections=64)
    async with httpx.AsyncClient(base_url=base, trust_env=False, timeout=30, limits=limits) as client:
        async def submit():
            async with semaphore:
                if time.monotonic_ns() >= window_end:
                    return
                start = time.monotonic_ns()
                token = experiment_id + ":" + str(uuid.uuid4())
                status = "exception"
                record = {"submission_token": token, "task_id": "", "submit_start_ns": start,
                          "accepted_ns": "", "transport_status": "", "resolved_from_event": False}
                submissions[token] = record
                try:
                    response = await client.post("/tasks", json={"experiment_id": token,
                        "input": {"subject": "Mock concurrency", "duration": cfg["duration"]}})
                    status = response.status_code
                    response.raise_for_status()
                    task_id = response.json()["task_id"]
                    active.add(task_id)
                    record.update(task_id=task_id, accepted_ns=time.monotonic_ns())
                except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                    status = type(exc).__name__
                    # Never replay a creation whose outcome is unknown. Reconcile with
                    # the persisted TASK_CREATED event before releasing its load slot.
                    uncertain[token] = start
                finally:
                    record["transport_status"] = status
                    controller.record("http_controller", start, operation="/tasks", status=status)

        last_tick = loop_started
        try:
            while True:
                now = time.monotonic_ns()
                for i, h in enumerate(hosts):
                    if h["process"].poll() is not None and i not in failed_hosts:
                        raise RuntimeError(f"Agent host {i} exited unexpectedly: {h['process'].returncode}")
                if now < window_end:
                    await asyncio.gather(*(submit() for _ in range(max(0, cfg["tasks"]-len(active)-len(uncertain)))))
                if cfg.get("fault") and not faults and now >= window_start + int(cfg["seconds"]*.5e9):
                    victim = hosts[0]
                    ids = json.loads(victim["manifest"].read_text())["agent_ids"]
                    with sqlite3.connect(f"file:{directory/'coordinator.db'}?mode=ro", uri=True) as db:
                        db.row_factory = sqlite3.Row
                        affected = [dict(row) for row in db.execute(
                            "SELECT task_id,step_id,epoch,owner FROM steps WHERE status='RUNNING' AND owner IN ("
                            + ",".join("?" for _ in ids) + ")", ids)]
                    at = time.monotonic_ns()
                    victim["process"].kill()
                    victim["process"].wait(timeout=5)
                    failed_hosts.add(0)
                    faults.append({"kind": "SIGKILL_AGENT_HOST", "at_ns": at,
                                   "pid": victim["process"].pid, "agent_ids": ids, "affected": affected})
                    hosts.append(launch_host(directory, cfg, handles, victim["count"], "replacement"))
                    write_json(directory/"faults.json", faults)
                started, status = time.monotonic_ns(), "exception"
                observed = []
                try:
                    response = await client.get("/progress", params={"after_seq": seq, "include_created": "true"})
                    status = response.status_code
                    response.raise_for_status()
                    observed = response.json()
                except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                    status = type(exc).__name__
                finally:
                    controller.record("http_controller", started, operation="/progress", status=status)
                for event in observed:
                    seq = max(seq, event["seq"])
                    tid, token = event["task_id"], event["experiment_id"]
                    if event["kind"] == "TASK_CREATED":
                        if token in submissions:
                            record = submissions[token]
                            if not record["task_id"]:
                                record.update(task_id=tid, accepted_ns=event["at_mono_ns"], resolved_from_event=True)
                            uncertain.pop(token, None)
                        active.add(tid)
                    else:
                        terminals[tid] = event
                        active.discard(tid)
                for token, since in list(uncertain.items()):
                    if time.monotonic_ns()-since >= 30e9:
                        # Record unmatched submissions; late arrivals are still discovered by
                        # the event cursor and included in the final database-based analysis.
                        uncertain.pop(token)
                        submissions[token]["transport_status"] += ":unmatched_after_30s"
                now = time.monotonic_ns()
                if now-last_tick >= 1e9:
                    ticks.append({"at_ns": now, "inflight": len(active), "uncertain_submissions": len(uncertain), "submitted": len(submissions),
                                  "terminal": len(terminals)})
                    last_tick = now
                if now >= window_end and not active and not uncertain:
                    break
                if now >= end_drain:
                    timeout_ids = sorted(active)
                    for task_id in timeout_ids:
                        await client.post(f"/tasks/{task_id}/abort", json={"reason": "benchmark_drain_timeout"})
                    break
                await asyncio.sleep(cfg["observe_interval"])
        finally:
            controller.close()
            write_csv(directory/"submissions.csv", submissions.values())
            write_csv(directory/"load_timeseries.csv", ticks)
            write_json(directory/"window.json", {"experiment_id": experiment_id,
                "load_start_ns": loop_started, "start_ns": window_start, "end_ns": window_end,
                "drain_finished_ns": time.monotonic_ns(), "timeout_task_ids": timeout_ids,
                "definition": "Throughput: successes finishing within window. Latencies: tasks created within window, followed through drain."})
            write_json(directory/"faults.json", faults)

def analyze_case(directory):
    directory = Path(directory)
    cfg = json.loads((directory/"config.json").read_text())
    window = json.loads((directory/"window.json").read_text())
    lo, hi = window["start_ns"], window["end_ns"]
    db = sqlite3.connect(directory/"coordinator.db")
    db.row_factory = sqlite3.Row
    tasks = [dict(r) for r in db.execute("SELECT task_id,status FROM tasks")]
    events = [dict(r) for r in db.execute("SELECT * FROM events ORDER BY seq")]
    step_states = list(db.execute("SELECT task_id,step_id,status FROM steps"))
    db.close()
    tool = sqlite3.connect(directory/"tool.db")
    report_counts = dict(tool.execute("SELECT c.task_id,COUNT(*) FROM reports r JOIN tool_calls c USING(logical_call_id) GROUP BY c.task_id"))
    tool_kinds = dict(tool.execute("SELECT kind,COUNT(*) FROM tool_events GROUP BY kind"))
    duplicate_effects = sum(n-1 for n in report_counts.values() if n > 1)
    tool.close()
    created, finished, claims = {}, {}, []
    for event in events:
        if event["kind"] == "TASK_CREATED":
            created[event["task_id"]] = event["at_mono_ns"]
        elif event["kind"] in ("TASK_SUCCEEDED", "TASK_FAILED"):
            finished[event["task_id"]] = event["at_mono_ns"]
        elif event["kind"] == "STEP_CLAIMED":
            claims.append(event)
    timeout_ids = set(window["timeout_task_ids"])
    rows = []
    for task in tasks:
        tid = task["task_id"]
        end = finished.get(tid)
        rows.append({**task, "status": "TIMEOUT" if tid in timeout_ids else task["status"],
                     "created_ns": created[tid], "finished_ns": end,
                     "elapsed_s": (end-created[tid])/1e9 if end else None,
                     "measurement_cohort": int(lo <= created[tid] < hi), "reports": report_counts.get(tid, 0)})
    write_csv(directory/"tasks.csv", rows)
    write_csv(directory/"events.csv", events)
    cohort = [r for r in rows if r["measurement_cohort"]]
    successful = [r for r in cohort if r["status"] == "SUCCEEDED"]
    count_in_window = sum(r["status"] == "SUCCEEDED" and lo <= (r["finished_ns"] or 0) < hi for r in rows)
    success_ids = {r["task_id"] for r in rows if r["status"] == "SUCCEEDED"}
    incomplete_steps = sum(r["task_id"] in success_ids and r["status"] != "SUCCEEDED" for r in step_states)
    audit = {"duplicate_effects": duplicate_effects,
             "successful_tasks_without_one_report": sum(report_counts.get(tid, 0) != 1 for tid in success_ids),
             "successful_tasks_with_incomplete_steps": incomplete_steps,
             "all_tasks_terminal": all(r["status"] in ("SUCCEEDED", "FAILED", "TIMEOUT") for r in rows)}
    audit["passed"] = (not duplicate_effects and not audit["successful_tasks_without_one_report"]
                       and not incomplete_steps and audit["all_tasks_terminal"])
    write_json(directory/"audit.json", audit)
    metrics = {}
    failures = {}
    for path in sorted((directory/"telemetry").glob("*.csv")):
        role = path.name.split("-")[0]
        with path.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                if not lo <= int(row["start_ns"]) < hi:
                    continue
                kind, operation = row["kind"], row["operation"]
                key = f"{role}.{kind}.{operation}"
                if kind in ("http_client", "http_server", "http_controller", "transaction"):
                    metrics.setdefault(key, []).append(float(row["duration_ms"]))
                    if row["status"] not in ("200", "201", "204", "ok"):
                        failures[key] = failures.get(key, 0)+1
                    if kind == "http_client" and operation == "/claim" and row["status"] == "204":
                        failures["empty_claim"] = failures.get("empty_claim", 0)+1
                if kind in ("transaction", "event_loop", "process"):
                    detail = json.loads(row["detail"])
                    for k, value in detail.items():
                        metrics.setdefault(f"{role}.{kind}.{k}", []).append(value)
    distributions = {k: {**distribution(v), "errors": failures.get(k, 0)} for k, v in metrics.items()}
    write_json(directory/"distributions.json", distributions)
    recovery = []
    for fault in json.loads((directory/"faults.json").read_text()):
        for affected in fault["affected"]:
            later = next((e for e in claims if e["task_id"] == affected["task_id"]
                and e["step_id"] == affected["step_id"] and e["epoch"] > affected["epoch"]
                and e["at_mono_ns"] >= fault["at_ns"]), None)
            recovery.append({**affected, "fault_at_ns": fault["at_ns"],
                             "reclaimed_ns": later["at_mono_ns"] if later else None,
                             "recovery_s": (later["at_mono_ns"]-fault["at_ns"])/1e9 if later else None})
    write_csv(directory/"fault_recovery.csv", recovery)
    def metric(key, name="p99"):
        return distributions.get(key, {}).get(name)
    latency = distribution([r["elapsed_s"] for r in successful])
    claim_n = metric("agent.http_client./claim", "n") or 0
    summary = {"agents": cfg["agents"], "host_processes": cfg["hosts"], "inflight_target": cfg["tasks"],
        "duration_s": cfg["duration"], "repeat": cfg["repeat"], "group": cfg["group"], "fault": cfg["fault"],
        "measurement_seconds": (hi-lo)/1e9, "completed_in_window": count_in_window,
        "throughput_tasks_s": count_in_window/((hi-lo)/1e9),
        "cohort_tasks": len(cohort), "cohort_succeeded": len(successful),
        "cohort_failed": sum(r["status"] == "FAILED" for r in cohort),
        "cohort_timeout": sum(r["status"] == "TIMEOUT" for r in cohort),
        "success_rate": len(successful)/len(cohort) if cohort else None,
        **{f"task_latency_{k}_s": v for k, v in latency.items() if k != "n"},
        "task_latency_n": latency["n"], "claim_p99_ms": metric("agent.http_client./claim"),
        "claim_requests": claim_n, "empty_claims": failures.get("empty_claim", 0),
        "empty_claim_ratio": failures.get("empty_claim", 0)/claim_n if claim_n else None,
        "renew_background_p99_ms": metric("agent.http_client.renew_background"),
        "renew_background_requests": metric("agent.http_client.renew_background", "n") or 0,
        "renew_background_errors": failures.get("agent.http_client.renew_background", 0),
        "result_p99_ms": metric("agent.http_client./result"),
        "coordinator_tx_p99_ms": metric("coordinator.transaction."),
        "coordinator_begin_p99_ms": metric("coordinator.transaction.begin_wait_ms"),
        "coordinator_commit_p99_ms": metric("coordinator.transaction.commit_or_rollback_ms"),
        "coordinator_loop_p99_ms": metric("coordinator.event_loop.lag_ms"),
        "coordinator_cpu_mean": metric("coordinator.process.cpu_percent_one_core", "mean"),
        "lease_expired": sum(e["kind"] == "LEASE_EXPIRED" and lo <= e["at_mono_ns"] < hi for e in events),
        "fault_affected_steps": len(recovery),
        "fault_reclaimed_steps": sum(r["reclaimed_ns"] is not None for r in recovery),
        "fault_recovery_mean_s": (sum(r["recovery_s"] for r in recovery if r["recovery_s"] is not None)/
                                 sum(r["recovery_s"] is not None for r in recovery)) if any(r["recovery_s"] is not None for r in recovery) else None,
        "duplicate_effects": duplicate_effects, "audit_passed": audit["passed"],
        "total_tasks": len(rows), "total_reports": sum(report_counts.values()),
        "path": str(directory)}
    write_json(directory/"summary.json", summary)
    return summary

def run_case(directory, cfg):
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    if (directory/"coordinator.db").exists():
        raise ValueError(f"Existing case: {directory}")
    write_json(directory/"config.json", cfg)
    write_json(directory/"environment.json", environment())
    settings = {**cfg, "telemetry": True, "max_retries": 5, "drop_rate": 0}
    handles, hosts = None, []
    try:
        handles = start_services(directory, settings)
        for i in range(cfg["hosts"]):
            count = cfg["agents"]//cfg["hosts"] + int(i < cfg["agents"] % cfg["hosts"])
            hosts.append(launch_host(directory, cfg, handles, count, str(i)))
        deadline = time.monotonic()+90
        while not all(h["manifest"].exists() for h in hosts):
            for h in hosts:
                if h["process"].poll() is not None:
                    raise RuntimeError(f"Host failed: {h['manifest']}")
            if time.monotonic() > deadline:
                raise TimeoutError("Host startup")
            time.sleep(.05)
        asyncio.run(exercise(directory, cfg, handles, hosts))
    except BaseException as exc:
        write_json(directory/"error.json", {"type": type(exc).__name__, "message": str(exc)})
        raise
    finally:
        stop_hosts(hosts)
        if handles:
            stop_children(handles)
    summary = analyze_case(directory)
    if summary["coordinator_tx_p99_ms"] is None or summary["coordinator_loop_p99_ms"] is None:
        raise RuntimeError("Missing server telemetry")
    if cfg["fault"] and (summary["fault_affected_steps"] == 0 or
                         summary["fault_reclaimed_steps"] != summary["fault_affected_steps"]):
        raise RuntimeError("Fault experiment did not observe every affected step being reclaimed")
    if not summary["audit_passed"]:
        raise RuntimeError("Database invariant audit failed")
    write_json(directory/"complete.json", {"audit_passed": True})
    return summary

def matrix(args):
    cases = []
    for repeat in range(args.repeats):
        for duration in (.15, 2.0):
            for n in args.levels:
                cases.append(dict(agents=n, tasks=2*n, duration=duration, repeat=repeat, group="scale", fault=False))
        if not args.scale_only:
            for m in (10, 50, 100):
                cases.append(dict(agents=100, tasks=m, duration=2.0, repeat=repeat, group="tasks", fault=False))
            cases.append(dict(agents=100, tasks=200, duration=2.0, repeat=repeat, group="fault", fault=True))
    random.Random(args.seed).shuffle(cases)
    return [{**dict(ttl=5., renew_interval=.5, rpc_timeout=1., tool_timeout=1., poll_interval=.05,
                    observe_interval=.1, warmup=args.warmup, seconds=args.seconds,
                    drain_timeout=120., seed=args.seed, hosts=args.hosts), **c} for c in cases]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["run", "suite", "analyze", "_host"])
    parser.add_argument("path")
    parser.add_argument("--agents", type=int, default=10)
    parser.add_argument("--tasks", type=int, default=20)
    parser.add_argument("--hosts", type=int, default=4)
    parser.add_argument("--duration", type=float, default=.15)
    parser.add_argument("--seconds", type=float, default=120)
    parser.add_argument("--warmup", type=float, default=10)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--levels", type=lambda x: [int(v) for v in x.split(",")], default=[10,50,100,200])
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--fault", action="store_true")
    parser.add_argument("--scale-only", action="store_true")
    parser.add_argument("--work-root", help="Runtime databases/logs on local scratch; copy completed cases to path")
    args = parser.parse_args()
    if args.command == "_host":
        asyncio.run(agent_host(args.path))
        return
    if args.command == "analyze":
        print(json.dumps(analyze_case(args.path), ensure_ascii=False))
        return
    if args.seconds <= 0 or args.warmup < 0 or args.hosts < 1 or args.repeats < 1:
        parser.error("Invalid timing, hosts, or repeats")
    root = Path(args.path).resolve()
    if args.command == "run":
        cfg = matrix(args)[0]
        cfg.update(agents=args.agents, tasks=args.tasks, duration=args.duration, fault=args.fault, group="pilot", repeat=0)
        if args.agents < args.hosts or args.tasks < 1:
            parser.error("Need agents >= hosts and tasks >= 1")
        print(json.dumps(run_case(root, cfg), ensure_ascii=False), flush=True)
    else:
        root.mkdir(parents=True, exist_ok=True)
        cases = matrix(args)
        if min(args.levels) < args.hosts:
            parser.error("Need all agent counts >= host count")
        plan_path = root/"plan.json"
        if plan_path.exists() and json.loads(plan_path.read_text()) != cases:
            raise ValueError("Resume requires identical experiment plan")
        write_json(plan_path, cases)
        summaries = []
        for i, cfg in enumerate(cases):
            directory = root/f"{i:02d}_{cfg['group']}_n{cfg['agents']}_m{cfg['tasks']}_d{cfg['duration']}_r{cfg['repeat']}"
            if (directory/"complete.json").exists():
                summary = json.loads((directory/"summary.json").read_text())
            else:
                print(f"START {i+1}/{len(cases)} {directory.name}", flush=True)
                runtime = Path(args.work_root).resolve()/directory.name if args.work_root else directory
                summary = run_case(runtime, cfg)
                if runtime != directory:
                    summary["runtime_directory"] = str(runtime)
                    summary["path"] = str(directory)
                    write_json(runtime/"summary.json", summary)
                    shutil.copytree(runtime, directory)
            summaries.append(summary)
            write_csv(root/"summary.csv", summaries)
            print(f"DONE {i+1}/{len(cases)} throughput={summary['throughput_tasks_s']:.3f} "
                  f"success={summary['success_rate']} audit={summary['audit_passed']}", flush=True)
        write_json(root/"completed.json", {"cases": len(summaries), "all_audits_passed": all(s["audit_passed"] for s in summaries)})

if __name__ == "__main__":
    main()

"""单元测试、真实多进程故障回归和三组可复现实验。"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import random
import socket
import statistics
import subprocess
import sys
import time
import uuid

import httpx

from agent import load_model_config, run_agent
from coordinator import WORKFLOW, encode


ROOT = Path(__file__).resolve().parent


def wait_for(predicate, timeout=20, interval=.025):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        try:
            value = predicate()
            if value:
                return value
        except httpx.TransportError:
            pass
        time.sleep(interval)
    raise TimeoutError(f"等待条件超时（{timeout}s）")


def _free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _launch(handles, role):
    settings, work_dir = handles["settings"], handles["work_dir"]
    args = [sys.executable, str(ROOT / f"{role}.py"), "--db", str(work_dir / f"{role}.db"),
            "--port", str(handles[f"{role}_port"])]
    if role == "coordinator":
        args += ["--lease-ttl", str(settings["ttl"]), "--max-retries", str(settings.get("max_retries", 20)),
                 "--scan-interval", ".1", "--retry-delay", str(settings.get("retry_delay", 0))]
        for key, flag in [("unsafe_submit", "--unsafe-submit"), ("restart", "--restart-baseline")]:
            if settings.get(key):
                args.append(flag)
    else:
        args += ["--response-delay", str(settings["tool_timeout"] + .5),
                 "--drop-response-rate", str(settings.get("drop_rate", 0)), "--seed", str(settings.get("seed", 42))]
        for key, flag in [("no_dedup", "--no-dedup"), ("no_fencing", "--no-fencing")]:
            if settings.get(key):
                args.append(flag)
    log = (work_dir / f"{role}.log").open("ab")
    environment = dict(os.environ)
    if settings.get("telemetry"):
        environment["DISTRIBUTED_TELEMETRY_DIR"] = str((work_dir / "telemetry").resolve())
    process = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, env=environment,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    handles["services"][role] = process
    handles["logs"].append(log)
    def ready():
        if process.poll() is not None:
            raise RuntimeError(f"{role} 启动失败，查看 {work_dir / (role + '.log')}")
        return handles["client"].get(handles[role] + "/health").status_code == 200
    wait_for(ready)


def start_services(work_dir, settings):
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    if (work_dir / "coordinator.db").exists():
        raise ValueError(f"输出目录已有数据库，请指定新目录：{work_dir}")
    coordinator_port, tool_port = _free_port(), _free_port()
    while tool_port == coordinator_port:
        tool_port = _free_port()
    handles = {"settings": settings, "work_dir": work_dir, "services": {}, "agents": {}, "logs": [],
               "coordinator_port": coordinator_port, "tool_port": tool_port,
               "coordinator": f"http://127.0.0.1:{coordinator_port}", "tool": f"http://127.0.0.1:{tool_port}",
               "client": httpx.Client(timeout=3, trust_env=False), "ctx": mp.get_context("spawn"), "busy": set()}
    handles["notifications"] = handles["ctx"].Queue()
    try:
        _launch(handles, "coordinator"); _launch(handles, "tool")
        return handles
    except BaseException:
        stop_children(handles)
        raise


def start_agents(settings, control=None):
    handles = control
    started = []
    for _ in range(settings.get("agents", 3)):
        gate, commands = handles["ctx"].Event(), handles["ctx"].Queue()
        gate.set()
        config = {"coordinator_url": handles["coordinator"], "tool_url": handles["tool"],
                  "capabilities": ["prepare", "analyze", "summarize", "archive"], "concurrency": 1,
                  "renew_interval": settings["renew_interval"], "tool_timeout": settings["tool_timeout"],
                  "rpc_timeout": settings["rpc_timeout"], "backend": settings.get("backend", "mock"),
                  "model": settings.get("model"), "model_base_url": settings.get("model_base_url"),
                  "model_timeout": settings.get("model_timeout", 60),
                  "max_model_tokens": settings.get("max_model_tokens", 1200),
                  "model_config": settings.get("model_config"),
                  "poll_interval": settings.get("poll_interval", .05),
                  "telemetry_dir": str(handles["work_dir"] / "telemetry") if settings.get("telemetry") else None}
        ctl = {"gate": gate, "commands": commands, "notifications": handles["notifications"],
               "mode": "recovery" if settings.get("recovery") else "pause",
               "pause_point": "mid_compute" if settings.get("ttl_mode") else "before_result",
               "pause_step": "analyze_a"}
        process = handles["ctx"].Process(target=run_agent, args=(config, None if settings.get("ungated") else ctl), daemon=True)
        process.start()
        handles["agents"][process.pid] = {"process": process, "gate": gate, "commands": commands}
        started.append(process)
    return started


def _api(handles, path, body=None, tool=False, allow_error=False):
    response = handles["client"].request("GET" if body is None else "POST",
                                         handles["tool" if tool else "coordinator"] + path, json=body)
    if not allow_error:
        response.raise_for_status()
    return response


def _messages(handles):
    result = []
    while True:
        try:
            msg = handles["notifications"].get_nowait()
        except queue.Empty:
            break
        if msg["event"] == "claimed":
            handles["busy"].add(msg["pid"])
        elif msg["event"] == "idle":
            handles["busy"].discard(msg["pid"])
        result.append(msg)
    return result


def _kill_agent(handles, pid):
    process = handles["agents"][pid]["process"]
    if process.is_alive():
        process.terminate()
    process.join(timeout=5)
    if process.is_alive():
        process.kill(); process.join(timeout=5)
    handles["busy"].discard(pid)


def _replacement(handles):
    start_agents({**handles["settings"], "agents": 1}, handles)


def _tool_call(task_id, epoch=1, report=None):
    return {"task_id": task_id, "step_id": "archive", "logical_call_id": f"{task_id}:archive:archive_report:0",
            "epoch": epoch, "report": report if report is not None else {"title": "固定报告", "content": "固定内容"}}


def _fencing_probe(handles):
    task_id = "probe-" + str(uuid.uuid4())
    first = _api(handles, "/apply", _tool_call(task_id, 2), tool=True).json()
    old = _api(handles, "/apply", _tool_call(task_id, 1), tool=True, allow_error=True)
    task_id2 = "probe-" + str(uuid.uuid4())
    a = _api(handles, "/apply", _tool_call(task_id2, 1), tool=True).json()
    b = _api(handles, "/apply", _tool_call(task_id2, 2), tool=True).json()
    if not handles["settings"].get("no_fencing"):
        assert old.status_code == 409 and old.json()["code"] == "LEASE_LOST"
    else:
        assert old.status_code == 200
    assert a["result"] == b["result"]
    return {"old_tool_requests": 1, "old_tool_rejected": int(old.status_code == 409),
            "probe_task_ids": [task_id, task_id2], "first": first}


def run_case(scenario, settings, handles):
    experiment_id = str(uuid.uuid4())
    state = {"experiment_id": experiment_id, "scenario": scenario, "task_ids": [], "records": [],
             "faults": [], "start_ns": time.monotonic_ns(), "old_submissions": 0, "old_accepted": 0,
             "settings": dict(settings),
             "stats_before": _api(handles, "/stats").json()}
    if scenario == "fencing":
        state.update(_fencing_probe(handles))
        state.update(status="SUCCEEDED", finished_ns=time.monotonic_ns())
        return collect_results(handles, state)
    duration = settings.get("duration", .12)
    source = {"subject": settings.get("subject", "多 Agent 可靠性研究"), "duration": duration}
    if settings.get("documents"):
        source["documents"] = settings["documents"]
    if scenario == "recovery":
        source["max_compute_claims"] = settings["max_total_claims"]
    def submit():
        task = _api(handles, "/tasks", {"experiment_id": experiment_id, "input": source}).json()["task_id"]
        state["task_ids"].append(task)
        return task
    current = submit()
    seed = settings.get("case_seed", settings.get("seed", 42))
    rng = random.Random(seed)
    plan = [rng.random() < settings.get("probability", 0) for _ in range(settings.get("max_total_claims", 40))]
    state["failure_plan"], state["case_seed"] = plan, seed
    decisions, waiting, dispatched = {}, {}, set()
    injected = False
    held = None
    old_payload = None
    printed_seq = 0
    end = time.monotonic() + settings.get("case_timeout", 60)
    try:
        while time.monotonic() < end:
            messages = _messages(handles)
            events = _api(handles, f"/events?experiment_id={experiment_id}").json()
            if settings.get("show_progress"):
                for event in events:
                    if event["seq"] > printed_seq and event["kind"] in ("STEP_CLAIMED", "STEP_SUCCEEDED", "STEP_RETRY", "TASK_FAILED"):
                        print(f"{event['kind']}: {event['step_id'] or current} epoch={event['epoch']}", flush=True)
                if events:
                    printed_seq = events[-1]["seq"]
            claims = [event for event in events if event["kind"] == "STEP_CLAIMED" and event["step_id"] != "archive"]
            for msg in messages:
                assignment = msg.get("assignment", {})
                if msg["event"] != "pause":
                    continue
                if assignment.get("task_id") not in state["task_ids"]:
                    handles["agents"][msg["pid"]]["gate"].set(); continue
                state["records"].append({**msg, "observed_ns": time.monotonic_ns()})
                key = (assignment["task_id"], assignment["step_id"], assignment["epoch"])
                ctl = handles["agents"][msg["pid"]]
                if scenario == "recovery" and msg["point"] == "after_claim":
                    waiting[key] = msg
                    continue
                if scenario == "recovery" and msg["point"] == "mid_compute":
                    _kill_agent(handles, msg["pid"])
                    state["faults"].append({"task_id": key[0], "step_id": key[1], "epoch": key[2],
                                            "at_ns": time.monotonic_ns(), "alive": False})
                    _replacement(handles)
                    continue
                if scenario in ("crash", "stale", "coordinator_restart") and not injected:
                    old_payload = msg["payload"]
                    _kill_agent(handles, msg["pid"])
                    injected = True
                    state["faults"].append({"task_id": key[0], "step_id": key[1], "epoch": key[2],
                                            "at_ns": time.monotonic_ns(), "alive": False})
                    if scenario == "coordinator_restart":
                        process = handles["services"]["coordinator"]
                        process.terminate(); process.wait(timeout=5)
                        _launch(handles, "coordinator")
                        replay = _api(handles, "/result", old_payload, allow_error=True)
                        assert replay.status_code == 409
                    _replacement(handles)
                    continue
                if scenario == "stale" and old_payload is not None:
                    assert assignment["epoch"] > old_payload["epoch"]
                    replay = _api(handles, "/result", old_payload, allow_error=True)
                    if replay.status_code not in (200, 409):
                        replay.raise_for_status()
                    state["old_submissions"] += 1
                    state["old_accepted"] += int(replay.status_code == 200)
                    old_payload = None
                if scenario == "ttl" and not injected:
                    injected = True
                    held = {"pid": msg["pid"], "release_at": time.monotonic() + settings.get("pause_duration", 3)}
                    state["faults"].append({"task_id": key[0], "step_id": key[1], "epoch": key[2],
                                            "at_ns": time.monotonic_ns(), "alive": True})
                    continue
                ctl["gate"].set()
            if scenario == "recovery":
                for claim in claims:
                    key = (claim["task_id"], claim["step_id"], claim["epoch"])
                    if key not in decisions:
                        if len(decisions) >= len(plan):
                            state["budget_exhausted"] = True
                            break
                        index = len(decisions)
                        decisions[key] = index
                        state["records"].append({"event": "fault_decision", "index": index,
                                                   "fail": plan[index], "claim_seq": claim["seq"], "key": key})
                    if key in waiting and key not in dispatched:
                        msg = waiting[key]
                        ctl = handles["agents"][msg["pid"]]
                        ctl["commands"].put({"key": key, "fail": plan[decisions[key]]})
                        ctl["gate"].set()
                        dispatched.add(key)
            if held and time.monotonic() >= held["release_at"]:
                handles["agents"][held["pid"]]["gate"].set(); held = None
            if state.get("budget_exhausted"):
                _api(handles, f"/tasks/{current}/abort", {"reason": "attempt_budget_exhausted"})
            view = _api(handles, f"/tasks/{current}").json()
            if view["status"] == "FAILED":
                events = _api(handles, f"/events?experiment_id={experiment_id}").json()
                if any(e["task_id"] == current and e["kind"] == "TASK_FAILED" and
                       e["details"].get("reason") == "ATTEMPT_BUDGET_EXHAUSTED" for e in events):
                    state["budget_exhausted"] = True
            if view["status"] == "FAILED" and scenario == "recovery" and settings.get("restart") and not state.get("budget_exhausted"):
                # 状态与事件是两次 HTTP 读取；过期事务可能提交在两者之间。
                events = _api(handles, f"/events?experiment_id={experiment_id}").json()
                assert any(e["kind"] == "LEASE_EXPIRED" and e["task_id"] == current for e in events)
                _api(handles, f"/tasks/{current}/abort", {"reason": "restart_after_lease_expired"})
                current = submit()
                continue
            if view["status"] != "RUNNING":
                state.update(status=view["status"], finished_ns=time.monotonic_ns())
                break
            time.sleep(.015)
        else:
            state.update(status="TIMEOUT", finished_ns=time.monotonic_ns())
        if "status" not in state:
            state.update(status="FAILED", finished_ns=time.monotonic_ns())
        state["draws_used"] = len(decisions)
        if scenario == "stale":
            assert state["old_submissions"] == 1
        return collect_results(handles, state)
    finally:
        for key, msg in waiting.items():
            if key not in dispatched:
                handles["agents"][msg["pid"]]["commands"].put({"key": key, "abort": True})
        for task_id in state["task_ids"]:
            with _ignore_transport():
                _api(handles, f"/tasks/{task_id}/abort", {"reason": "case_cleanup"})
        for ctl in handles["agents"].values():
            ctl["gate"].set()
        def idle():
            _messages(handles)
            alive = {pid for pid, ctl in handles["agents"].items() if ctl["process"].is_alive()}
            return not (handles["busy"] & alive)
        wait_for(idle, timeout=10)


def _ignore_transport():
    from contextlib import suppress
    return suppress(httpx.TransportError)


def collect_results(handles, state):
    ids = state["task_ids"]
    events = _api(handles, f"/events?experiment_id={state['experiment_id']}").json()
    snapshot = _api(handles, "/snapshot" + ("?task_ids=" + ",".join(ids) if ids else "?task_ids=unused"), tool=True).json()
    views = [_api(handles, f"/tasks/{task_id}").json() for task_id in ids]
    claims = [e for e in events if e["kind"] == "STEP_CLAIMED" and e["step_id"] != "archive"]
    latencies = []
    false_takeovers = 0
    for fault in state["faults"]:
        expiry = any(e["kind"] == "LEASE_EXPIRED" and e["task_id"] == fault["task_id"] and
                     e["step_id"] == fault["step_id"] and e["epoch"] == fault["epoch"] for e in events)
        false_takeovers += int(expiry and fault["alive"])
        next_claim = next((e for e in claims if e["at_mono_ns"] >= fault["at_ns"] and
                           ((e["task_id"] == fault["task_id"] and e["step_id"] == fault["step_id"] and e["epoch"] > fault["epoch"])
                            or (handles["settings"].get("restart") and e["task_id"] != fault["task_id"]))), None)
        if next_claim:
            latencies.append((next_claim["at_mono_ns"] - fault["at_ns"]) / 1e9)
    stats = _api(handles, "/stats").json()
    delta = {key: stats[key] - state["stats_before"][key] for key in stats}
    grouped = {}
    for report in snapshot["reports"]:
        key = report["logical_call_id"]; grouped[key] = grouped.get(key, 0) + 1
    row = {"scenario": state["scenario"], "experiment_id": state["experiment_id"], "status": state["status"],
           "elapsed_s": (state["finished_ns"] - state["start_ns"]) / 1e9,
           "compute_claims": len(claims), "repeated_steps": len(claims) - len({e["step_id"] for e in claims}),
           "faults": len(state["faults"]), "draws_used": state.get("draws_used", 0),
           "recovery_s": statistics.mean(latencies) if latencies else "", "recovery_samples": len(latencies),
           "false_takeovers": false_takeovers, "pause_attempts": sum(f["alive"] for f in state["faults"]),
           "report_count": len(snapshot["reports"]), "duplicate_effects": sum(max(0, n - 1) for n in grouped.values()),
           "dedup_hits": sum(e["kind"] == "DEDUP_HIT" for e in snapshot["events"]),
           "old_submissions": state["old_submissions"], "old_accepted": state["old_accepted"],
           "old_tool_requests": state.get("old_tool_requests", 0), "old_tool_rejected": state.get("old_tool_rejected", 0),
           "renew_requests": delta["requests"], "renew_success": delta["success"],
           "renew_rejected": delta["rejected"],
           "renew_mean_ms": delta["processing_ns"] / max(1, delta["requests"]) / 1e6}
    return {"row": row, "state": state, "events": events, "tool": snapshot, "tasks": views}


def export_results(results, work_dir, trace=False):
    directory = Path(work_dir); directory.mkdir(parents=True, exist_ok=True)
    rows = [result["row"] for result in results]
    if rows:
        columns = list(dict.fromkeys(key for row in rows for key in row))
        with (directory / "results.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns); writer.writeheader(); writer.writerows(rows)
    (directory / "config.json").write_text(json.dumps([r["state"] for r in results], ensure_ascii=False, indent=2), encoding="utf-8")
    if trace:
        (directory / "traces.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


def stop_children(handles):
    for ctl in handles.get("agents", {}).values():
        process = ctl["process"]
        if process.is_alive():
            process.terminate()
        process.join(timeout=5)
        if process.is_alive():
            process.kill(); process.join(timeout=5)
        ctl["commands"].cancel_join_thread(); ctl["commands"].close()
    for process in handles.get("services", {}).values():
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill(); process.wait(timeout=5)
    for log in handles.get("logs", []):
        log.close()
    if "notifications" in handles:
        handles["notifications"].cancel_join_thread(); handles["notifications"].close()
    handles["client"].close()


def _settings(**overrides):
    return {"ttl": 1.5, "renew_interval": .3, "tool_timeout": .3, "rpc_timeout": .3,
            "max_retries": 30, "seed": 42, "agents": 3, "duration": .15,
            "max_total_claims": 40, "case_timeout": 60, **overrides}


def _check_case(result, settings):
    row, events = result["row"], result["events"]
    assert row["status"] == "SUCCEEDED", row
    if row["scenario"] != "fencing":
        assert row["report_count"] >= 1
    if row["scenario"] == "normal":
        summary = next(e["seq"] for e in events if e["kind"] == "STEP_CLAIMED" and e["step_id"] == "summarize")
        for step in ("analyze_a", "analyze_b"):
            assert next(e["seq"] for e in events if e["kind"] == "STEP_SUCCEEDED" and e["step_id"] == step) < summary
    if row["scenario"] in ("crash", "coordinator_restart"):
        assert sum(e["kind"] == "STEP_CLAIMED" and e["step_id"] == "prepare" for e in events) == 1
        expected = "LEASE_EXPIRED" if row["scenario"] == "crash" else "COORDINATOR_RECOVERY"
        assert any(e["kind"] == expected for e in events)
    if row["scenario"] == "response_loss":
        if settings.get("no_dedup"):
            assert row["duplicate_effects"] > 0
        else:
            assert row["report_count"] == 1 and row["dedup_hits"] >= 1
    if row["scenario"] == "stale":
        assert row["old_submissions"] == 1
        assert row["old_accepted"] == int(bool(settings.get("unsafe_submit")))


def run_regression(output_dir):
    results = []
    for scenario in ("normal", "crash", "response_loss", "stale", "coordinator_restart"):
        settings = _settings(drop_rate=1 if scenario == "response_loss" else 0,
                             max_retries=0 if scenario == "coordinator_restart" else 5)
        directory = Path(output_dir) / scenario
        handles = start_services(directory, settings)
        try:
            start_agents(settings, handles)
            result = run_case(scenario, settings, handles)
            _check_case(result, settings)
            if scenario == "response_loss":
                task_id = result["state"]["task_ids"][-1]
                view = result["tasks"][-1]
                call = _tool_call(task_id, view["steps"]["archive"]["epoch"], {"changed": True})
                conflict = _api(handles, "/apply", call, tool=True, allow_error=True)
                assert conflict.status_code == 409 and conflict.json()["code"] == "PAYLOAD_CONFLICT"
                snap = _api(handles, f"/snapshot?task_ids={task_id}", tool=True).json()
                assert len(snap["reports"]) == 1 and any(e["kind"] == "PAYLOAD_CONFLICT" for e in snap["events"])
                result["tool"] = snap
            if scenario == "stale":
                result["state"]["tool_probe"] = _fencing_probe(handles)
            export_results([result], directory, trace=True)
            results.append(result)
            print(f"PASS regression/{scenario}", flush=True)
        finally:
            stop_children(handles)
    export_results(results, output_dir, trace=False)
    return results


def run_batch(settings, cases, output_dir):
    handles = start_services(output_dir, settings)
    results = []
    try:
        start_agents(settings, handles)
        for index, scenario in enumerate(cases):
            case_settings = {**settings, "case_seed": settings["seed"] + index}
            result = run_case(scenario, case_settings, handles)
            result["row"].update(ttl=settings["ttl"], renew_interval=settings["renew_interval"],
                                 probability=settings.get("probability", 0), policy="restart" if settings.get("restart") else "checkpoint",
                                 mode=settings.get("mode", "strict"), case_seed=case_settings["case_seed"])
            if scenario in ("response_loss", "stale", "fencing"):
                _check_case(result, settings)
            results.append(result)
            print(f"{scenario}/{index + 1}: {result['row']['status']}", flush=True)
        export_results(results, output_dir)
        if results:
            export_results([results[0]], Path(output_dir) / "example", trace=True)
        return results
    finally:
        stop_children(handles)


def run_recovery(settings, output_dir):
    all_results = []
    for p in settings["probabilities"]:
        for restart in (False, True):
            config = {**settings, "probability": p, "restart": restart, "recovery": True,
                      "max_retries": settings["max_total_claims"]}
            results = run_batch(config, ["recovery"] * settings["repeats"],
                                Path(output_dir) / f"p{p}_{'restart' if restart else 'checkpoint'}")
            all_results.extend(results)
    export_results(all_results, output_dir)
    return all_results


def run_ttl(settings, output_dir):
    all_results = []
    minimum = min(settings["ttls"])
    duration = max(settings.get("duration", .15), 2 * max([settings["renew_interval"], *settings.get("renew_intervals", [])]))
    for ttl in settings["ttls"]:
        config = {**settings, "ttl": ttl, "ttl_mode": True, "duration": duration,
                  "tool_timeout": min(.3, minimum / 5), "rpc_timeout": min(.3, minimum / 5)}
        all_results.extend(run_batch(config, ["ttl"] * settings["repeats"], Path(output_dir) / f"ttl{ttl}"))
    for interval in settings.get("renew_intervals", []):
        config = {**settings, "renew_interval": interval, "ttl_mode": True, "duration": duration,
                  "tool_timeout": min(.3, settings["ttl"] / 5), "rpc_timeout": min(.3, settings["ttl"] / 5)}
        all_results.extend(run_batch(config, ["ttl"] * settings["repeats"], Path(output_dir) / f"renew{interval}"))
    export_results(all_results, output_dir)
    return all_results


def run_safety(settings, output_dir):
    all_results = []
    modes = [("strict", {}, ["response_loss", "stale", "fencing"]),
             ("no_dedup", {"no_dedup": True}, ["response_loss"]),
             ("unsafe_submit", {"unsafe_submit": True}, ["stale"]),
             ("no_fencing", {"no_fencing": True}, ["fencing"])]
    for name, flags, cases in modes:
        config = {**settings, **flags, "mode": name, "drop_rate": 1 if name in ("strict", "no_dedup") else 0}
        all_results.extend(run_batch(config, cases * settings["repeats"], Path(output_dir) / name))
    export_results(all_results, output_dir)
    return all_results


def run_demo(settings, output_dir):
    """Run a real or Mock demo, optionally losing the first archive response."""
    scenario = settings.get("demo_scenario", "normal")
    config = {**settings, "agents": settings.get("demo_agents", 2), "duration": 0, "max_retries": 2,
              "show_progress": True, "ungated": True,
              "drop_rate": 1 if scenario == "response_loss" else 0,
              "retry_delay": 2 if settings["backend"] == "deepseek" else 0}
    print(f"Starting local services; backend={config['backend']}", flush=True)
    handles = start_services(output_dir, config)
    try:
        start_agents(config, handles)
        result = run_case(scenario, config, handles)
        export_results([result], output_dir, trace=True)
        if result["row"]["status"] != "SUCCEEDED":
            errors = [step["last_error"] for task in result["tasks"] for step in task["steps"].values() if step["last_error"]]
            raise SystemExit(f"演示任务 {result['row']['status']}：{'；'.join(errors) or '等待超时，请查看 traces.json'}")
        _check_case(result, config)
        task = result["tasks"][-1]
        report = task["steps"]["summarize"]["output"]["report"]
        path = Path(output_dir) / "report.json"
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"SUCCEEDED backend={config['backend']} task_id={task['task_id']}")
        print(f"report: {path.resolve()}")
        print(f"reports archived: {result['row']['report_count']}")
        return result
    finally:
        stop_children(handles)


def plot_results(csv_path, output_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with Path(csv_path).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("CSV 无实验数据")
    output_dir = Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    scenario = rows[0]["scenario"] if rows[0]["scenario"] in ("recovery", "ttl") else "safety"
    if scenario == "recovery":
        group_keys, metrics = ("probability", "policy"), ("elapsed_s", "repeated_steps", "success_rate")
    elif scenario == "ttl":
        group_keys, metrics = ("ttl", "renew_interval"), ("recovery_s", "false_takeover_rate", "renew_requests")
    else:
        group_keys, metrics = ("mode", "scenario"), ("duplicate_effects", "old_accept_rate", "tool_reject_rate")
    groups = {}
    for row in rows:
        key = tuple(row.get(k, "") for k in group_keys)
        groups.setdefault(key, []).append(row)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for axis, metric in zip(axes, metrics):
        labels, means, errors = [], [], []
        for key, values in sorted(groups.items()):
            if metric == "success_rate":
                nums = [float(v["status"] == "SUCCEEDED") for v in values]
            elif metric == "old_accept_rate":
                nums = [float(v["old_accepted"]) / float(v["old_submissions"]) for v in values if float(v["old_submissions"]) > 0]
            elif metric == "tool_reject_rate":
                nums = [float(v["old_tool_rejected"]) / float(v["old_tool_requests"]) for v in values if float(v["old_tool_requests"]) > 0]
            elif metric == "false_takeover_rate":
                nums = [float(v["false_takeovers"]) / max(1, float(v["pause_attempts"])) for v in values]
            else:
                nums = [float(v[metric]) for v in values if v.get(metric, "") != "" and
                        (metric != "elapsed_s" or v["status"] == "SUCCEEDED")]
            if nums:
                labels.append("/".join(key) + f"\nn={len(nums)}")
                means.append(statistics.mean(nums)); errors.append(statistics.stdev(nums) if len(nums) > 1 else 0)
        axis.bar(range(len(means)), means, yerr=errors, capsize=3)
        axis.set_xticks(range(len(labels)), labels, rotation=55, ha="right")
        axis.set_title(metric); axis.grid(axis="y", alpha=.2)
    fig.suptitle(f"{scenario}: mean and sample standard deviation")
    fig.tight_layout()
    path = output_dir / f"{scenario}.png"
    fig.savefig(path, dpi=180); fig.savefig(path.with_suffix(".svg")); plt.close(fig)
    print(path)
    return path


def run_unit(output_dir):
    """集中验证事务、执行权与异步收尾，不为薄包装建立重复测试。"""
    import asyncio
    from concurrent.futures import ThreadPoolExecutor
    import tempfile
    import threading
    import unittest
    from unittest.mock import patch
    from agent import AgentWorker, FatalError, LeaseLost, RetryableError
    from coordinator import Runtime, create_app as coordinator_app
    from tool import ToolStore, create_app as tool_app

    class RuntimeTests(unittest.TestCase):
        def setUp(self):
            self.directory = tempfile.TemporaryDirectory()
            self.path = Path(self.directory.name) / "coordinator.db"
            self.runtime = Runtime(self.path, 1, max_retries=1)
            self.now = 1_000_000_000
            self.clock = patch("coordinator.time.monotonic_ns", side_effect=lambda: self.now)
            self.clock.start()
            self.task = self.runtime.create_task({"experiment_id": "case-1", "input": {"subject": "test"}})["task_id"]

        def tearDown(self):
            self.clock.stop(); self.runtime.close(); self.directory.cleanup()

        def claim(self, agent="a", capabilities=None):
            return self.runtime.claim(agent, capabilities or ["prepare", "analyze", "summarize", "archive"])

        def submit(self, a, value, agent="a"):
            return self.runtime.submit_result(a["task_id"], a["step_id"], agent, a["epoch"], value)

        def test_dependencies_and_immutable_inputs(self):
            self.assertEqual(self.runtime.task_view(self.task)["status"], "RUNNING")
            self.assertIsNone(self.claim(capabilities=["analyze"]))
            prepare = self.claim(); self.submit(prepare, {"documents": ["source"]})
            a, b = self.claim(), self.claim("b")
            self.assertEqual({a["step_id"], b["step_id"]}, {"analyze_a", "analyze_b"})
            self.submit(a, {"text": "a"})
            self.assertIsNone(self.claim(capabilities=["summarize"]))
            self.submit(b, {"text": "b"}, "b")
            summary = self.claim(capabilities=["summarize"])
            self.assertEqual(summary["input"]["deps"][a["step_id"]], {"text": "a"})

        def test_concurrent_claim_has_one_owner(self):
            barrier = threading.Barrier(2)
            def contender(name):
                other = Runtime(self.path, 1)
                try:
                    barrier.wait(timeout=5)
                    return other.claim(name, ["prepare"])
                finally:
                    other.close()
            with ThreadPoolExecutor(2) as pool:
                futures = [pool.submit(contender, name) for name in ("one", "two")]
                results = [f.result() for f in futures]
            self.assertEqual(sum(result is not None for result in results), 1)

        def test_expired_result_and_renew_rejected_before_reaper(self):
            a = self.claim(); self.now += 1_000_000_001
            self.assertEqual(self.submit(a, {})["code"], "LEASE_LOST")
            self.assertEqual(self.runtime.renew(self.task, a["step_id"], "a", a["epoch"])["code"], "LEASE_LOST")
            events = self.runtime.read_events(self.task)
            self.assertEqual(sum(e["kind"] == "STALE_REJECTED" for e in events), 2)
            self.assertEqual(self.runtime.task_view(self.task)["steps"]["prepare"]["status"], "RUNNING")

        def test_reclaim_preserves_input_and_rejects_old_generation(self):
            old = self.claim(); self.now += 1_100_000_000
            self.assertEqual(self.runtime.reap_expired(), 1)
            new = self.claim("b")
            self.assertGreater(new["epoch"], old["epoch"])
            self.assertEqual(old["input"], new["input"])
            self.assertEqual(self.submit(old, {})["code"], "LEASE_LOST")
            self.assertNotIn("code", self.submit(new, {"documents": []}, "b"))

        def test_retry_budget_and_backoff(self):
            self.runtime.retry_delay = .2
            for index in range(2):
                a = self.claim()
                self.runtime.fail_step(self.task, a["step_id"], "a", a["epoch"], "temporary", True)
                if index == 0:
                    self.assertIsNone(self.claim())
                    self.now += 200_000_000
            self.assertEqual(self.runtime.task_view(self.task)["status"], "FAILED")
            self.assertIsNone(self.claim())

        def test_fatal_failure_revokes_all_other_steps(self):
            prepare = self.claim(); self.submit(prepare, {"documents": []})
            a, b = self.claim(), self.claim("b")
            self.runtime.fail_step(self.task, a["step_id"], "a", a["epoch"], "fatal", False)
            self.assertEqual(self.runtime.task_view(self.task)["status"], "FAILED")
            self.assertEqual(self.submit(b, {}, "b")["code"], "LEASE_LOST")

        def test_duplicate_commit_and_transaction_rollback(self):
            a = self.claim()
            before = len(self.runtime.read_events(self.task))
            with patch.object(self.runtime, "_emit", side_effect=RuntimeError("disk failure")):
                with self.assertRaises(RuntimeError):
                    self.submit(a, {"documents": []})
            self.assertEqual(self.runtime.task_view(self.task)["steps"]["prepare"]["status"], "RUNNING")
            self.assertEqual(len(self.runtime.read_events(self.task)), before)
            self.submit(a, {"documents": []})
            before = len(self.runtime.read_events(self.task))
            self.assertTrue(self.submit(a, {"documents": []})["already_committed"])
            self.assertEqual(len(self.runtime.read_events(self.task)), before)
            self.assertEqual(self.submit(a, {"changed": True})["code"], "LEASE_LOST")

        def test_restart_refunds_last_attempt_and_preserves_completed_step(self):
            prepare = self.claim(); self.submit(prepare, {"documents": ["fixed"]})
            a = self.claim()
            self.runtime.db.execute("UPDATE steps SET max_retries=0")
            self.runtime.close(); self.runtime = Runtime(self.path, 1, max_retries=0)
            self.assertEqual(self.runtime.recover_startup()["recovered_steps"], 1)
            view = self.runtime.task_view(self.task)
            self.assertEqual(view["steps"]["prepare"]["output"], {"documents": ["fixed"]})
            self.assertEqual(view["steps"][a["step_id"]]["attempts"], 0)
            self.assertEqual(self.submit(a, {})["code"], "LEASE_LOST")
            new = self.claim("b", ["analyze"])
            self.assertEqual(self.runtime.task_view(self.task)["steps"][new["step_id"]]["attempts"], 1)

        def test_restart_baseline_waits_for_expiry_and_cannot_reclaim(self):
            self.runtime.restart_baseline = True
            a = self.claim()
            self.assertEqual(self.runtime.reap_expired(), 0)
            self.now += 1_100_000_000
            self.assertEqual(self.runtime.reap_expired(), 1)
            self.assertEqual(self.runtime.task_view(self.task)["status"], "FAILED")
            self.assertIsNone(self.claim("b"))
            self.assertTrue(any(e["kind"] == "LEASE_EXPIRED" for e in self.runtime.read_events(self.task)))

        def test_compute_budget_is_atomic_and_shared_across_restarts(self):
            self.runtime.abort_task(self.task, "test_setup")
            request = {"experiment_id": "bounded", "input": {"max_compute_claims": 1}}
            task_id = self.runtime.create_task(request)["task_id"]
            a = self.claim(); self.submit(a, {"documents": []})
            self.assertIsNone(self.claim("b"))
            self.assertEqual(self.runtime.task_view(task_id)["status"], "FAILED")
            second = self.runtime.create_task(request)["task_id"]
            self.assertIsNone(self.claim("b"))
            self.assertEqual(self.runtime.task_view(second)["status"], "FAILED")
            events = self.runtime.read_events(experiment_id="bounded")
            self.assertEqual(sum(e["kind"] == "STEP_CLAIMED" for e in events), 1)

        def test_invalid_inputs_and_event_case_filter(self):
            for invalid in (-1, float("nan"), True):
                with self.assertRaises(ValueError):
                    self.runtime.create_task({"input": {"duration": invalid}})
            for documents in ([], "one document", [""]):
                with self.assertRaises(ValueError):
                    self.runtime.create_task({"input": {"documents": documents}})
            other = self.runtime.create_task({"experiment_id": "case-2"})["task_id"]
            self.assertTrue(all(e["task_id"] == other for e in self.runtime.read_events(experiment_id="case-2")))
            with self.assertRaises(ValueError):
                self.runtime.claim("a", [])

    class ToolTests(unittest.TestCase):
        def setUp(self):
            self.directory = tempfile.TemporaryDirectory()
            self.path = Path(self.directory.name) / "tool.db"
            self.store = ToolStore(self.path)

        def tearDown(self):
            self.store.close(); self.directory.cleanup()

        def test_stable_id_across_epochs_and_json_order(self):
            first = self.store.apply(_tool_call("t", 1, {"a": 1, "b": 2}))
            again = self.store.apply(_tool_call("t", 2, {"b": 2, "a": 1}))
            self.assertEqual(first["result"], again["result"])
            self.assertTrue(again["dedup_hit"])
            self.assertEqual(len(self.store.snapshot()["reports"]), 1)

        def test_conflict_and_fencing_events_survive_rejection(self):
            self.store.apply(_tool_call("t", 2))
            self.assertEqual(self.store.apply(_tool_call("t", 1))["code"], "LEASE_LOST")
            self.assertEqual(self.store.apply(_tool_call("t", 2, {"changed": True}))["code"], "PAYLOAD_CONFLICT")
            snap = self.store.snapshot()
            self.assertEqual([e["kind"] for e in snap["events"]], ["EFFECT_COMMITTED", "STALE_TOOL_REJECTED", "PAYLOAD_CONFLICT"])
            self.assertEqual(len(snap["reports"]), 1)

        def test_no_dedup_upsert_and_no_fencing_ablation(self):
            self.store.dedup = False
            a, b = self.store.apply(_tool_call("t", 1)), self.store.apply(_tool_call("t", 2))
            snap = self.store.snapshot()
            self.assertNotEqual(a["result"]["report_id"], b["result"]["report_id"])
            self.assertEqual((len(snap["calls"]), len(snap["reports"])), (1, 2))
            self.store.fencing = False; self.store.dedup = True
            self.assertTrue(self.store.apply(_tool_call("t", 1))["dedup_hit"])
            self.assertEqual(self.store.snapshot()["calls"][0]["max_epoch"], 2)

        def test_atomic_effect_and_audit_rollback(self):
            self.store.db.execute("CREATE TRIGGER inject_failure BEFORE INSERT ON tool_events BEGIN SELECT RAISE(ABORT,'injected'); END")
            import sqlite3
            with self.assertRaises(sqlite3.IntegrityError):
                self.store.apply(_tool_call("t"))
            snap = self.store.snapshot()
            self.assertEqual((len(snap["reports"]), len(snap["calls"])), (0, 0))

        def test_concurrent_tool_calls_commit_one_effect(self):
            barrier = threading.Barrier(2)
            def apply():
                store = ToolStore(self.path)
                try:
                    barrier.wait(timeout=5)
                    return store.apply(_tool_call("t"))["result"]
                finally:
                    store.close()
            with ThreadPoolExecutor(2) as pool:
                futures = [pool.submit(apply) for _ in range(2)]
                self.assertEqual(futures[0].result(), futures[1].result())
            self.assertEqual(len(self.store.snapshot()["reports"]), 1)

    class AsyncTests(unittest.IsolatedAsyncioTestCase):
        async def asyncSetUp(self):
            # 协议测试使用独立配置，避免读取用户真实的本地密钥。
            self.config_patch = patch("agent.load_model_config", return_value={})
            self.config_reader = self.config_patch.start()
            self.addCleanup(self.config_patch.stop)

        async def test_local_config_bom_priority_and_cli_override(self):
            import os
            with tempfile.TemporaryDirectory() as directory:
                config_path = Path(directory) / "model.json"
                config_path.write_text(json.dumps({"api_key": "file-test-key", "model": "file-model",
                                                   "base_url": "https://file.test/v1"}), encoding="utf-8-sig")
                with patch("agent.load_model_config", wraps=load_model_config), patch.dict(os.environ, {
                    "DEEPSEEK_API_KEY": "env-test-key", "DEEPSEEK_MODEL": "env-model", "DEEPSEEK_BASE_URL": "https://env.test"}):
                    worker = AgentWorker("http://c", "http://t", ["analyze"], 1, backend="deepseek", model_config=str(config_path))
                    try:
                        self.assertEqual((worker.api_key, worker.model, worker.model_base_url),
                                         ("file-test-key", "file-model", "https://file.test/v1"))
                    finally:
                        await worker.client.aclose()
                    worker = AgentWorker("http://c", "http://t", ["analyze"], 1, backend="deepseek",
                                         model_config=str(config_path), model="cli-model", model_base_url="https://cli.test")
                    try:
                        self.assertEqual((worker.model, worker.model_base_url), ("cli-model", "https://cli.test"))
                    finally:
                        await worker.client.aclose()
                    config_path.write_text('{"api_key":""}', encoding="utf-8")
                    worker = AgentWorker("http://c", "http://t", ["analyze"], 1, backend="deepseek", model_config=str(config_path))
                    try:
                        self.assertEqual(worker.api_key, "env-test-key")
                    finally:
                        await worker.client.aclose()

        async def test_local_config_invalid_content_and_mock_independence(self):
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "invalid.json"
                for content in ['{"api_key":"file-test-secret",', '[]', '{"api_key":123}', '{"unknown":"x"}']:
                    path.write_text(content, encoding="utf-8")
                    with self.assertRaises(ValueError) as caught:
                        load_model_config(path)
                    self.assertNotIn("file-test-secret", str(caught.exception))
                with self.assertRaisesRegex(ValueError, "不存在"):
                    load_model_config(Path(directory) / "missing.json")
                worker = AgentWorker("http://c", "http://t", ["prepare"], 1,
                                     backend="mock", model_config=str(path))
                try:
                    self.config_reader.assert_not_called()
                finally:
                    await worker.client.aclose()

        async def test_local_config_default_path_is_relative_to_agent_script(self):
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "deepseek.local.json"
                path.write_text('{"api_key":"default-file-test-key"}', encoding="utf-8")
                with patch("agent.__file__", str(Path(directory) / "agent.py")):
                    self.assertEqual(load_model_config()["api_key"], "default-file-test-key")
                with patch("agent.__file__", str(Path(directory) / "other" / "agent.py")):
                    self.assertEqual(load_model_config(), {})

        async def test_deepseek_missing_key_fails_before_startup(self):
            import os
            with patch.dict(os.environ, {"DEEPSEEK_API_KEY": ""}):
                with self.assertRaisesRegex(ValueError, "DEEPSEEK_API_KEY"):
                    AgentWorker("http://c", "http://t", ["analyze"], 1, backend="deepseek")

        async def test_deepseek_request_contract_and_usage(self):
            import os
            with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "unit-key"}):
                worker = AgentWorker("http://c", "http://t", ["analyze"], 1,
                                     backend="deepseek", model_base_url="https://model.test/v1")
            await worker.client.aclose()
            async def handler(request):
                body = json.loads(request.content)
                self.assertEqual(str(request.url), "https://model.test/v1/chat/completions")
                self.assertEqual(request.headers["authorization"], "Bearer unit-key")
                self.assertEqual(body["response_format"], {"type": "json_object"})
                self.assertEqual(body["thinking"], {"type": "disabled"})
                self.assertIn("JSON", body["messages"][0]["content"])
                return httpx.Response(200, json={"choices": [{"message": {"content": '{"text":"连接成功"}'}, "finish_reason": "stop"}],
                                                 "usage": {"prompt_tokens": 12, "completion_tokens": 6}})
            worker.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
            try:
                output, metadata = await worker.model_json("连接测试", {"test": True}, ("text",))
                self.assertEqual(output, {"text": "连接成功"})
                self.assertEqual(metadata["usage"]["prompt_tokens"], 12)
            finally:
                await worker.client.aclose()

        async def test_deepseek_failure_classification_and_invalid_output(self):
            import os
            with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "unit-key"}):
                worker = AgentWorker("http://c", "http://t", ["analyze"], 1, backend="deepseek")
            await worker.client.aclose()
            modes = [(401, {}, FatalError), (402, {}, FatalError), (429, {}, RetryableError),
                     (503, {}, RetryableError)]
            for content in ["", "not-json", '{"text":""}', "[]"]:
                modes.append((200, {"choices": [{"message": {"content": content}}]}, RetryableError))
            modes.append((200, {"choices": [{"message": {"content": '{}'}, "finish_reason": "length"}]}, RetryableError))
            for status, response_body, exception in modes:
                with self.subTest(status=status, body=response_body):
                    worker.client = httpx.AsyncClient(transport=httpx.MockTransport(
                        lambda request: httpx.Response(status, json=response_body)))
                    try:
                        with self.assertRaises(exception) as caught:
                            await worker.model_json("测试", {}, ("text",))
                        self.assertNotIn("unit-key", str(caught.exception))
                    finally:
                        await worker.client.aclose()
            def disconnected(request):
                raise httpx.ConnectError("offline")
            worker.client = httpx.AsyncClient(transport=httpx.MockTransport(disconnected))
            try:
                with self.assertRaises(RetryableError):
                    await worker.model_json("测试", {}, ("text",))
            finally:
                await worker.client.aclose()

        async def test_deepseek_pipeline_renews_during_long_model_calls(self):
            import os
            with tempfile.TemporaryDirectory() as directory:
                runtime = Runtime(Path(directory) / "c.db", .4)
                store = ToolStore(Path(directory) / "t.db")
                c_app, t_app = coordinator_app(runtime, .02), tool_app(store)
                async with c_app.router.lifespan_context(c_app), t_app.router.lifespan_context(t_app):
                    c_transport, t_transport = httpx.ASGITransport(app=c_app), httpx.ASGITransport(app=t_app)
                    model_calls = []
                    async def dispatch(request):
                        if request.url.host == "coord":
                            return await c_transport.handle_async_request(request)
                        if request.url.host == "archive":
                            return await t_transport.handle_async_request(request)
                        body = json.loads(request.content)
                        self.assertEqual(request.headers["authorization"], "Bearer unit-key")
                        supplied = json.loads(body["messages"][1]["content"])
                        model_calls.append(supplied)
                        await asyncio.sleep(.6)
                        result = {"title": "模型报告", "content": "汇总后的真实模型接口路径测试"} if "analyses" in supplied else {"text": "基于提供材料的分析"}
                        return httpx.Response(200, json={"choices": [{"message": {"content": encode(result)}, "finish_reason": "stop"}],
                                                       "usage": {"total_tokens": 30}})
                    model_config = Path(directory) / "model.json"
                    model_config.write_text(json.dumps({"api_key": "unit-key", "model": "local-test-model",
                                                        "base_url": "https://model.test"}), encoding="utf-8-sig")
                    with patch.dict(os.environ, {"DEEPSEEK_API_KEY": ""}), patch("agent.load_model_config", wraps=load_model_config):
                        worker = AgentWorker("http://coord", "http://archive", list({v["kind"] for v in WORKFLOW.values()}),
                                             1, backend="deepseek", model_config=str(model_config), model_timeout=2)
                    await worker.client.aclose()
                    worker.client = httpx.AsyncClient(transport=httpx.MockTransport(dispatch))
                    task_id = runtime.create_task({"input": {"subject": "故障恢复", "duration": 0,
                                                              "documents": ["步骤结果可以持久保存。", "超时后需要核对执行权。"]}})["task_id"]
                    running = asyncio.create_task(worker.run())
                    try:
                        deadline = asyncio.get_running_loop().time() + 8
                        while runtime.task_view(task_id)["status"] == "RUNNING" and asyncio.get_running_loop().time() < deadline:
                            await asyncio.sleep(.02)
                        view = runtime.task_view(task_id)
                        self.assertEqual(view["status"], "SUCCEEDED")
                        self.assertEqual(len(model_calls), 3)
                        self.assertEqual(len(model_calls[0]["documents"]), 2)
                        self.assertEqual(view["steps"]["summarize"]["output"]["report"]["title"], "模型报告")
                        self.assertGreater(runtime.stats()["success"], 8)
                        self.assertEqual(len(store.snapshot()["reports"]), 1)
                        self.assertNotIn("unit-key", encode(view))
                    finally:
                        running.cancel()
                        await asyncio.gather(running, return_exceptions=True)

        async def test_gate_wait_is_cancellable(self):
            worker = AgentWorker("http://c", "http://t", ["prepare"], 1, control={"gate": threading.Event()})
            task = asyncio.create_task(worker.wait_gate())
            await asyncio.sleep(.01); task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(task, .2)
            await worker.client.aclose()

        async def test_renewal_is_joined_before_final_renew_and_submit(self):
            worker = AgentWorker("http://c", "http://t", ["prepare"], 1)
            stopped, paths = [], []
            async def execute(a):
                await asyncio.sleep(.01); return {"ok": True}
            async def renew(a):
                try:
                    await asyncio.sleep(100)
                finally:
                    stopped.append(True)
            async def post(base, path, body, timeout):
                self.assertTrue(stopped); paths.append(path)
                return httpx.Response(200, json={"ok": True}, request=httpx.Request("POST", base + path))
            worker.execute, worker.renew_loop, worker._post = execute, renew, post
            await worker.run_step({"task_id": "t", "step_id": "prepare", "epoch": 1, "lease_ttl_seconds": 5})
            self.assertEqual(paths, ["/renew", "/result"])
            await worker.client.aclose()

        async def test_renewal_failure_cancels_work_without_submit(self):
            worker = AgentWorker("http://c", "http://t", ["prepare"], 1)
            cancelled = []
            async def execute(a):
                try:
                    await asyncio.sleep(100)
                finally:
                    cancelled.append(True)
            async def renew(a):
                await asyncio.sleep(.01); raise LeaseLost()
            worker.execute, worker.renew_loop = execute, renew
            await worker.run_step({"task_id": "t", "step_id": "prepare", "epoch": 1, "lease_ttl_seconds": 5})
            self.assertTrue(cancelled)
            await worker.client.aclose()

        async def test_tool_error_classification(self):
            worker = AgentWorker("http://c", "http://t", ["archive"], 1)
            worker._configure(5)
            assignment = {"task_id": "t", "step_id": "archive", "epoch": 1, "input": {"report": {}}}
            for status, code, exception in [(503, "TOOL_TEMPORARY_FAILURE", RetryableError),
                                             (409, "PAYLOAD_CONFLICT", FatalError), (409, "LEASE_LOST", LeaseLost)]:
                async def post(*args):
                    return httpx.Response(status, json={"code": code})
                worker._post = post
                with self.assertRaises(exception):
                    await worker.archive(assignment)
            async def disconnected(*args):
                raise httpx.ConnectError("offline")
            worker._post = disconnected
            with self.assertRaises(RetryableError):
                await worker.archive(assignment)
            await worker.client.aclose()

        async def test_http_contract_and_payload_conflict(self):
            with tempfile.TemporaryDirectory() as directory:
                runtime = Runtime(Path(directory) / "c.db", 1)
                app = coordinator_app(runtime)
                async with app.router.lifespan_context(app):
                    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                        self.assertEqual((await client.post("/claim", json={})).status_code, 422)
                        created = await client.post("/tasks", json={"input": {}})
                        self.assertEqual(created.status_code, 201)
                        self.assertEqual((await client.get("/tasks/missing")).status_code, 404)
                store = ToolStore(Path(directory) / "t.db"); app = tool_app(store)
                async with app.router.lifespan_context(app):
                    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                        self.assertEqual((await client.post("/apply", json=_tool_call("t"))).status_code, 200)
                        response = await client.post("/apply", json=_tool_call("t", report={"changed": True}))
                        self.assertEqual((response.status_code, response.json()["code"]), (409, "PAYLOAD_CONFLICT"))

    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromTestCase(cls)
                               for cls in (RuntimeTests, ToolTests, AsyncTests))
    from test_supplement import MeasurementTests, AsyncMeasurementTests
    for cls in (MeasurementTests, AsyncMeasurementTests):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(cls))
    result = unittest.TextTestRunner(verbosity=2, stream=sys.stdout).run(suite)
    directory = Path(output_dir); directory.mkdir(parents=True, exist_ok=True)
    (directory / "test_results.json").write_text(json.dumps(
        {"tests": result.testsRun, "failures": [(str(t), err) for t, err in result.failures],
         "errors": [(str(t), err) for t, err in result.errors], "successful": result.wasSuccessful()},
        ensure_ascii=False, indent=2), encoding="utf-8")
    if not result.wasSuccessful():
        raise SystemExit(1)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["unit", "regression", "recovery", "ttl", "safety", "plot", "demo"])
    parser.add_argument("--output", default="output/run")
    parser.add_argument("--input", help="plot 的 results.csv 路径")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--ttl", type=float, default=1.5)
    parser.add_argument("--ttls", default="2,5,10,20")
    parser.add_argument("--renew-interval", type=float, default=.3)
    parser.add_argument("--renew-intervals", default="")
    parser.add_argument("--probabilities", default="0,0.1,0.3,0.5")
    parser.add_argument("--pause-duration", type=float, default=3)
    parser.add_argument("--max-total-claims", type=int, default=40)
    parser.add_argument("--case-timeout", type=float, default=60)
    parser.add_argument("--demo-agents", type=int, default=2)
    parser.add_argument("--demo-scenario", choices=["normal", "response_loss"], default="normal")
    parser.add_argument("--telemetry", action="store_true")
    parser.add_argument("--poll-interval", type=float, default=.05)
    parser.add_argument("--backend", choices=["mock", "deepseek"], default="mock", help="仅 demo 可启用真实模型")
    parser.add_argument("--model")
    parser.add_argument("--model-base-url")
    parser.add_argument("--model-config", help="默认读取脚本同目录的 deepseek.local.json")
    parser.add_argument("--model-timeout", type=float, default=60)
    parser.add_argument("--max-model-tokens", type=int, default=1200)
    parser.add_argument("--subject", default="多 Agent 容错研究")
    parser.add_argument("--document", action="append", default=[], help="提供一条材料，可重复指定")
    args = parser.parse_args()
    if args.backend != "mock" and args.command != "demo":
        parser.error("真实模型仅用于 demo；故障测试和批量实验保持 Mock 模式")
    if args.command == "unit":
        run_unit(args.output); return
    if args.command == "regression":
        run_regression(args.output); return
    if args.command == "plot":
        if not args.input:
            parser.error("plot 需要 --input")
        plot_results(args.input, args.output); return
    settings = _settings(seed=args.seed, repeats=args.repeats, ttl=args.ttl,
                         tool_timeout=min(.3, args.ttl / 5), rpc_timeout=min(.3, args.ttl / 5),
                         renew_interval=args.renew_interval, pause_duration=args.pause_duration,
                         max_total_claims=args.max_total_claims, max_retries=args.max_total_claims,
                         case_timeout=args.case_timeout,
                         ttls=[float(v) for v in args.ttls.split(",")],
                         renew_intervals=[float(v) for v in args.renew_intervals.split(",") if v],
                         probabilities=[float(v) for v in args.probabilities.split(",")])
    if args.command == "demo":
        import os
        if args.backend == "deepseek":
            try:
                local_config = load_model_config(args.model_config)
            except ValueError as exc:
                parser.error(str(exc))
            if not (local_config.get("api_key") or os.environ.get("DEEPSEEK_API_KEY", "").strip()):
                parser.error("请在 deepseek.local.json 中填写 api_key，或设置 DEEPSEEK_API_KEY")
        settings.update(backend=args.backend, model=args.model, model_base_url=args.model_base_url,
                        model_timeout=args.model_timeout, max_model_tokens=args.max_model_tokens,
                        model_config=str(Path(args.model_config).expanduser().resolve()) if args.model_config else None,
                        subject=args.subject, documents=args.document,
                        demo_agents=args.demo_agents, demo_scenario=args.demo_scenario,
                        telemetry=args.telemetry, poll_interval=args.poll_interval)
        run_demo(settings, args.output)
        return
    if args.repeats < 1 or args.max_total_claims < 4:
        parser.error("repeats 至少为 1，max-total-claims 至少为 4")
    results = {"recovery": run_recovery, "ttl": run_ttl, "safety": run_safety}[args.command](settings, args.output)
    assert results
    plot_results(Path(args.output) / "results.csv", Path(args.output) / "figures")


if __name__ == "__main__":
    mp.freeze_support()
    main()

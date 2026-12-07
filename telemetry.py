"""Optional, process-local experiment instrumentation. No credentials or HTTP headers."""
from __future__ import annotations
import asyncio
import csv
import json
import os
from pathlib import Path
import time

FIELDS = ["kind", "start_ns", "end_ns", "duration_ms", "task_id", "step_id",
          "epoch", "agent_id", "operation", "status", "detail"]

class Recorder:
    def __init__(self, directory, role):
        self.path = Path(directory) / f"{role}-{os.getpid()}.csv"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Flush each completed observation to the OS before a process-kill experiment.
        self.stream = self.path.open("a", encoding="utf-8", newline="", buffering=1)
        self.writer = csv.DictWriter(self.stream, fieldnames=FIELDS)
        if self.path.stat().st_size == 0:
            self.writer.writeheader()

    @classmethod
    def from_env(cls, role):
        directory = os.environ.get("DISTRIBUTED_TELEMETRY_DIR")
        return cls(directory, role) if directory else None

    def record(self, kind, start_ns, end_ns=None, **fields):
        if self.stream.closed:
            return
        end_ns = time.monotonic_ns() if end_ns is None else end_ns
        if isinstance(fields.get("detail"), (dict, list)):
            fields["detail"] = json.dumps(fields["detail"], ensure_ascii=False, separators=(",", ":"))
        self.writer.writerow(dict(kind=kind, start_ns=start_ns, end_ns=end_ns,
                                  duration_ms=(end_ns-start_ns)/1e6, **fields))

    def close(self):
        self.stream.close()

class RequestObserver:
    def __init__(self, app, recorder):
        self.app, self.recorder = app, recorder

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        start, status = time.monotonic_ns(), 500
        async def observed_send(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)
        try:
            await self.app(scope, receive, observed_send)
        finally:
            self.recorder.record("http_server", start, operation=scope["path"], status=status)

async def monitor_loop(recorder, interval=.1):
    previous_cpu, previous_wall = time.process_time(), time.monotonic()
    count = 0
    while True:
        started = time.monotonic_ns()
        await asyncio.sleep(interval)
        ended = time.monotonic_ns()
        recorder.record("event_loop", started, ended,
                        detail={"lag_ms": max(0., (ended-started)/1e6-interval*1000)})
        count += 1
        if count % 10 == 0:
            now, cpu = time.monotonic(), time.process_time()
            recorder.record("process", ended, ended,
                            detail={"cpu_percent_one_core": 100*(cpu-previous_cpu)/(now-previous_wall)})
            previous_cpu, previous_wall = cpu, now

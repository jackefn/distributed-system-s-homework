"""Tests for experiment validity and observability, without online model requests."""
import asyncio
import csv
import json
from pathlib import Path
import sqlite3
import tempfile
import time
import unittest
from unittest.mock import patch
import httpx
from agent import AgentWorker, RetryableError
from benchmark import analyze_case, distribution, write_json
from coordinator import Runtime, WORKFLOW, create_app as coordinator_app, transaction
from telemetry import Recorder
from tool import ToolStore, create_app as tool_app

def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))

class MeasurementTests(unittest.TestCase):
    def test_percentiles_small_samples_and_empty(self):
        self.assertEqual(distribution([])["p99"], None)
        self.assertEqual(distribution([4])["p99"], 4)
        self.assertAlmostEqual(distribution([0, 10])["p95"], 9.5)

    def test_transaction_rollback_and_observation(self):
        with tempfile.TemporaryDirectory() as d:
            db = sqlite3.connect(":memory:", isolation_level=None)
            db.execute("CREATE TABLE items(x)")
            rec = Recorder(d, "test")
            with self.assertRaises(ValueError):
                with transaction(db, rec) as cur:
                    cur.execute("INSERT INTO items VALUES (1)")
                    raise ValueError("rollback")
            self.assertEqual(db.execute("SELECT COUNT(*) FROM items").fetchone()[0], 0)
            rec.close(); db.close()
            rows = read_rows(rec.path)
            self.assertEqual(rows[0]["status"], "ValueError")
            details = json.loads(rows[0]["detail"])
            self.assertTrue(all(v >= 0 for v in details.values()))

    def test_progress_is_incremental_and_read_only(self):
        with tempfile.TemporaryDirectory() as d:
            rt = Runtime(Path(d)/"c.db", 5)
            a = rt.create_task({})["task_id"]
            b = rt.create_task({})["task_id"]
            self.assertEqual(rt.progress(), [])
            rt.abort_task(a, "test")
            rt.abort_task(b, "test")
            changes = rt.db.total_changes
            first = rt.progress(limit=1)
            second = rt.progress(after_seq=first[0]["seq"])
            self.assertEqual([first[0]["task_id"], second[0]["task_id"]], [a,b])
            self.assertEqual(rt.db.total_changes, changes)
            self.assertEqual(rt.progress(after_seq=second[0]["seq"]), [])
            with self.assertRaises(ValueError):
                rt.progress(limit=0)
            rt.close()

    def test_latency_cohort_keeps_drain_and_failure(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d); (p/"telemetry").mkdir()
            rt = Runtime(p/"coordinator.db", 5)
            ids=[]
            for ns in (50,110,120):
                with patch("coordinator.time.monotonic_ns", return_value=ns*10**9):
                    ids.append(rt.create_task({})["task_id"])
            for tid, end, success in zip(ids,(150,250,180),(True,True,False)):
                with patch("coordinator.time.monotonic_ns", return_value=end*10**9):
                    with rt._tx() as cur:
                        cur.execute("UPDATE tasks SET status=? WHERE task_id=?", ("SUCCEEDED" if success else "FAILED",tid))
                        cur.execute("UPDATE steps SET status=? WHERE task_id=?", ("SUCCEEDED" if success else "BLOCKED",tid))
                        rt._emit(cur,"TASK_SUCCEEDED" if success else "TASK_FAILED",tid)
            rt.close()
            store=ToolStore(p/"tool.db")
            for tid in ids[:2]:
                store.apply({"task_id":tid,"step_id":"archive","logical_call_id":tid+":archive:archive_report:0",
                             "epoch":1,"report":{"title":"x"}})
            store.close()
            write_json(p/"config.json",dict(agents=10,hosts=2,tasks=20,duration=.15,repeat=0,group="test",fault=False))
            write_json(p/"window.json",dict(start_ns=100*10**9,end_ns=200*10**9,timeout_task_ids=[]))
            write_json(p/"faults.json",[])
            result=analyze_case(p)
            self.assertEqual(result["completed_in_window"],1)
            self.assertEqual(result["cohort_tasks"],2)
            self.assertEqual(result["success_rate"],.5)
            self.assertEqual(result["task_latency_p99_s"],140)
            self.assertTrue(result["audit_passed"])

class AsyncMeasurementTests(unittest.IsolatedAsyncioTestCase):
    async def test_parallel_attempt_context_and_renewal_classification(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            rt=Runtime(p/"c.db",.4)
            store=ToolStore(p/"t.db")
            ca,ta=coordinator_app(rt,.02),tool_app(store)
            recorder=Recorder(p/"telemetry","agent")
            model_count=0
            async with ca.router.lifespan_context(ca),ta.router.lifespan_context(ta):
                ct,tt=httpx.ASGITransport(app=ca),httpx.ASGITransport(app=ta)
                async def dispatch(request):
                    nonlocal model_count
                    if request.url.host=="coord": return await ct.handle_async_request(request)
                    if request.url.host=="archive": return await tt.handle_async_request(request)
                    model_count+=1
                    await asyncio.sleep(.16)
                    body=json.loads(request.content)
                    payload=json.loads(body["messages"][1]["content"])
                    result={"title":"report","content":"body"} if "analyses" in payload else {"text":"analysis"}
                    return httpx.Response(200,json={"choices":[{"message":{"content":json.dumps(result)}}],
                                                      "usage":{"total_tokens":10}})
                with patch("agent.load_model_config",return_value={"api_key":"secret-test-key"}):
                    worker=AgentWorker("http://coord","http://archive",
                        ["prepare","analyze","summarize","archive"],2,backend="deepseek",
                        renew_interval=.04,rpc_timeout=.1,tool_timeout=.1,recorder=recorder)
                await worker.client.aclose()
                worker.client=httpx.AsyncClient(transport=httpx.MockTransport(dispatch))
                tids={rt.create_task({"input":{"duration":0}})["task_id"] for _ in range(2)}
                running=asyncio.create_task(worker.run())
                try:
                    deadline=time.monotonic()+10
                    while any(rt.task_view(t)["status"]=="RUNNING" for t in tids):
                        if time.monotonic()>deadline: self.fail("Timed out")
                        await asyncio.sleep(.01)
                    self.assertTrue(all(rt.task_view(t)["status"]=="SUCCEEDED" for t in tids))
                finally:
                    running.cancel()
                    await asyncio.gather(running,return_exceptions=True)
                    recorder.close()
            rows=read_rows(recorder.path)
            models=[r for r in rows if r["kind"]=="model"]
            self.assertEqual(model_count,6)
            self.assertEqual({r["task_id"] for r in models},tids)
            self.assertTrue(all(r["step_id"] in ("analyze_a","analyze_b","summarize") for r in models))
            final=[r for r in rows if r["operation"]=="renew_final" and r["status"]=="200"]
            background=[r for r in rows if r["operation"]=="renew_background" and r["status"]=="200"]
            self.assertEqual(len(final),10)
            self.assertGreater(len(background),0)
            self.assertTrue(all(r["task_id"] in tids for r in background+final))
            self.assertNotIn("secret-test-key",recorder.path.read_text())
            self.assertEqual(worker.active,{})

    async def test_model_failed_attempt_is_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            recorder=Recorder(d,"agent")
            with patch("agent.load_model_config",return_value={"api_key":"secret-test-key"}):
                worker=AgentWorker("http://c","http://t",["analyze"],1,backend="deepseek",recorder=recorder)
            await worker.client.aclose()
            worker.client=httpx.AsyncClient(transport=httpx.MockTransport(lambda r:httpx.Response(429,json={"error":"rate limit"})))
            try:
                with self.assertRaises(RetryableError):
                    await worker.model_json("instruction",{"subject":"x"},("text",))
            finally:
                await worker.client.aclose(); recorder.close()
            rows=read_rows(recorder.path)
            self.assertEqual(len(rows),1)
            self.assertEqual(rows[0]["status"],"RetryableError")
            self.assertEqual(json.loads(rows[0]["detail"])["http_status"],429)
            self.assertNotIn("secret-test-key",recorder.path.read_text())

    async def test_distinct_workers_have_distinct_identity(self):
        workers=[AgentWorker("http://c","http://t",["analyze"],1) for _ in range(4)]
        try:
            self.assertEqual(len({w.agent_id for w in workers}),4)
            self.assertTrue(all(w.concurrency==1 for w in workers))
        finally:
            for w in workers: await w.client.aclose()

    async def test_lost_submission_response_reconciles_without_duplicate_creation(self):
        from benchmark import exercise
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            rt=Runtime(p/"coordinator.db",1)
            store=ToolStore(p/"tool.db")
            ca,ta=coordinator_app(rt,.02),tool_app(store)
            async with ca.router.lifespan_context(ca),ta.router.lifespan_context(ta):
                ct,tt=httpx.ASGITransport(app=ca),httpx.ASGITransport(app=ta)
                lost, reads_failed = False, False
                async def dispatch(request):
                    nonlocal lost, reads_failed
                    if request.url.host=="archive":
                        return await tt.handle_async_request(request)
                    if request.url.path=="/progress" and not reads_failed:
                        reads_failed=True
                        raise httpx.ReadError("injected progress interruption",request=request)
                    response=await ct.handle_async_request(request)
                    if request.url.path=="/tasks" and request.method=="POST" and not lost:
                        lost=True
                        raise httpx.ReadError("injected response loss after creation",request=request)
                    return response
                original_client=httpx.AsyncClient
                workers=[AgentWorker("http://coord","http://archive",
                    ["prepare","analyze","summarize","archive"],1) for _ in range(2)]
                for worker in workers:
                    await worker.client.aclose()
                    worker.client=original_client(transport=httpx.MockTransport(dispatch))
                running=[asyncio.create_task(w.run()) for w in workers]
                try:
                    with patch("benchmark.httpx.AsyncClient",
                        side_effect=lambda **kw: original_client(transport=httpx.MockTransport(dispatch),**kw)):
                        await exercise(p,dict(warmup=.1,seconds=.4,drain_timeout=3,tasks=2,
                            duration=.01,fault=False,observe_interval=.01),
                            {"coordinator":"http://coord"},[])
                    rows=read_rows(p/"submissions.csv")
                    self.assertTrue(lost and reads_failed)
                    self.assertEqual(sum(r["resolved_from_event"]=="True" for r in rows),1)
                    self.assertEqual(len(rows),rt.db.execute("SELECT COUNT(*) FROM tasks").fetchone()[0])
                    self.assertTrue(all(r["task_id"] for r in rows))
                    self.assertEqual(rt.db.execute("SELECT COUNT(*) FROM tasks WHERE status!='SUCCEEDED'").fetchone()[0],0)
                finally:
                    for task in running: task.cancel()
                    await asyncio.gather(*running,return_exceptions=True)

if __name__=="__main__":
    unittest.main(verbosity=2)

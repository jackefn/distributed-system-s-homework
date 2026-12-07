"""Pull 式 Agent：Mock/DeepSeek 执行、本地执行槽与租约续租。"""
from __future__ import annotations

import argparse
import asyncio
from contextvars import ContextVar
import time
from contextlib import suppress
import json
import os
from pathlib import Path
import queue
import uuid

import httpx

from coordinator import encode, finite_number, integer, text
from telemetry import Recorder

_ATTEMPT = ContextVar("attempt", default={})
_RENEW_PHASE = ContextVar("renew_phase", default="background")


class RetryableError(Exception):
    pass


class FatalError(Exception):
    pass


class LeaseLost(Exception):
    pass


def load_model_config(config_path=None):
    """读取本地模型配置；默认位置相对于脚本，不依赖启动目录。"""
    path = Path(config_path).expanduser() if config_path is not None else Path(__file__).with_name("deepseek.local.json")
    if not path.exists():
        if config_path is not None:
            raise ValueError(f"指定的模型配置文件不存在：{path}")
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (ValueError, UnicodeError):
        raise ValueError("模型配置文件必须是 UTF-8 JSON 对象，请检查引号和逗号") from None
    except OSError:
        raise ValueError(f"无法读取模型配置文件：{path}") from None
    if not isinstance(data, dict) or set(data) - {"api_key", "model", "base_url"}:
        raise ValueError("模型配置仅支持 api_key、model、base_url 三个字段")
    if any(not isinstance(value, str) for value in data.values()):
        raise ValueError("模型配置字段的值必须是字符串")
    return {key: value.strip() for key, value in data.items()}


class AgentWorker:
    def __init__(self, coordinator_url, tool_url, capabilities, concurrency,
                 renew_interval=None, tool_timeout=None, rpc_timeout=None, control=None,
                 backend="mock", model=None, model_base_url=None, model_timeout=60,
                 max_model_tokens=1200, model_config=None, poll_interval=.05,
                 recorder=None):
        self.coordinator_url, self.tool_url = coordinator_url.rstrip("/"), tool_url.rstrip("/")
        if not isinstance(capabilities, list) or not capabilities:
            raise ValueError("capabilities 必须非空")
        self.capabilities = [text(c, "capability") for c in capabilities]
        self.concurrency = integer(concurrency, "concurrency", 1)
        for name, val in [("renew_interval", renew_interval), ("tool_timeout", tool_timeout), ("rpc_timeout", rpc_timeout)]:
            if val is not None:
                finite_number(val, name)
        self.overrides = (renew_interval, tool_timeout, rpc_timeout)
        self.renew_interval, self.tool_timeout, self.rpc_timeout = renew_interval, tool_timeout, rpc_timeout or 1.0
        if backend not in ("mock", "deepseek"):
            raise ValueError("backend 必须为 mock 或 deepseek")
        self.backend = backend
        file_config = load_model_config(model_config) if backend == "deepseek" else {}
        model_env = os.environ.get("DEEPSEEK_MODEL") if backend == "deepseek" else None
        base_env = os.environ.get("DEEPSEEK_BASE_URL") if backend == "deepseek" else None
        self.model = text(model or file_config.get("model") or model_env or "deepseek-flash", "model")
        self.model_base_url = (model_base_url or file_config.get("base_url") or base_env or "https://api.deepseek.com").rstrip("/")
        url = httpx.URL(self.model_base_url)
        if url.scheme not in ("http", "https") or not url.host or url.userinfo or url.query or url.fragment:
            raise ValueError("模型地址应为不含密钥和查询参数的 HTTP/HTTPS 基础地址")
        self.model_timeout = finite_number(model_timeout, "model_timeout")
        self.max_model_tokens = integer(max_model_tokens, "max_model_tokens", 1)
        self.api_key = (file_config.get("api_key") or os.environ.get("DEEPSEEK_API_KEY", "").strip()) if backend == "deepseek" else ""
        if backend == "deepseek" and not self.api_key:
            raise ValueError("请在 deepseek.local.json 中填写 api_key，或设置 DEEPSEEK_API_KEY")
        self.agent_id, self.control, self.paused_tasks = str(uuid.uuid4()), control, set()
        self.client = httpx.AsyncClient(trust_env=False)
        self.poll_interval = finite_number(poll_interval, "poll_interval")
        self.recorder = recorder
        self.active = {}

    def _configure(self, ttl):
        defaults = (ttl / 3, min(1., ttl / 5), min(1., ttl / 5))
        values = [default if chosen is None else chosen for chosen, default in zip(self.overrides, defaults)]
        if any(not 0 < value < ttl / 2 for value in values):
            raise ValueError("续租间隔和请求超时必须小于 lease_ttl/2")
        self.renew_interval, self.tool_timeout, self.rpc_timeout = values

    def _record(self, kind, start, end=None, **fields):
        if self.recorder:
            identity = _ATTEMPT.get()
            self.recorder.record(kind, start, end, agent_id=self.agent_id,
                                 **{k: identity[k] for k in ("task_id", "step_id", "epoch") if k in identity},
                                 **fields)

    def _notify(self, event, **fields):
        self._record("agent", time.monotonic_ns(), operation=event)
        if self.control:
            self.control["notifications"].put({"event": event, "pid": os.getpid(),
                                                "agent_id": self.agent_id, **fields})

    async def _post(self, base, path, body, timeout):
        started, status = time.monotonic_ns(), "cancelled"
        try:
            async with asyncio.timeout(timeout):
                response = await self.client.post(base + path, json=body, timeout=timeout)
            status = response.status_code
            return response
        except (httpx.TransportError, TimeoutError) as exc:
            status = type(exc).__name__
            raise
        finally:
            operation = "renew_" + _RENEW_PHASE.get() if path == "/renew" else path
            self._record("http_client", started, operation=operation, status=status)

    def _identity(self, assignment):
        return {"task_id": assignment["task_id"], "step_id": assignment["step_id"],
                "agent_id": self.agent_id, "epoch": assignment["epoch"]}

    async def run(self):
        async with self.client:
            slots = [asyncio.create_task(self.slot_loop()) for _ in range(self.concurrency)]
            try:
                await asyncio.gather(*slots)
            finally:
                for slot in slots:
                    slot.cancel()
                await asyncio.gather(*slots, return_exceptions=True)

    async def slot_loop(self):
        while True:
            try:
                response = await self._post(self.coordinator_url, "/claim",
                                            {"agent_id": self.agent_id, "capabilities": self.capabilities}, self.rpc_timeout)
                if response.status_code >= 500:
                    await asyncio.sleep(.1); continue
                if response.status_code == 204:
                    await asyncio.sleep(self.poll_interval); continue
                response.raise_for_status()
                assignment = response.json()
                self._configure(assignment["lease_ttl_seconds"])
            except (httpx.TransportError, TimeoutError):
                await asyncio.sleep(.1); continue
            self._notify("claimed", assignment=assignment)
            try:
                await self.run_step(assignment)
            finally:
                self._notify("idle", task_id=assignment["task_id"])

    async def run_step(self, assignment):
        token = _ATTEMPT.set(self._identity(assignment))
        key = (assignment["task_id"], assignment["step_id"], assignment["epoch"])
        self.active[key] = assignment
        try:
            return await self._run_step(assignment)
        finally:
            self.active.pop(key, None)
            _ATTEMPT.reset(token)

    async def _run_step(self, assignment):
        self._configure(assignment["lease_ttl_seconds"])
        work = asyncio.create_task(self.execute(assignment))
        renewal = asyncio.create_task(self.renew_loop(assignment))
        try:
            done, _ = await asyncio.wait((work, renewal), return_when=asyncio.FIRST_COMPLETED)
            if renewal in done:
                await renewal
                raise LeaseLost("续租任务意外结束")
            body = self._identity(assignment)
            try:
                output = await work
                body["output"] = output
                path = "/result"
                await self.pause_point("before_result", assignment, body)
            except (RetryableError, FatalError) as exc:
                body.update(error=str(exc), retryable=isinstance(exc, RetryableError))
                path = "/failure"
            renewal.cancel()
            with suppress(asyncio.CancelledError):
                await renewal
            renewal_token = _RENEW_PHASE.set("final")
            try:
                await self.renew_once(assignment)
            finally:
                _RENEW_PHASE.reset(renewal_token)
            try:
                response = await self._post(self.coordinator_url, path, body, self.rpc_timeout)
                if response.status_code == 409:
                    raise LeaseLost("提交时执行权失效")
                if response.status_code >= 500:
                    self._notify("submit_unknown", task_id=assignment["task_id"])
                else:
                    response.raise_for_status()
            except (httpx.TransportError, TimeoutError):
                self._notify("submit_unknown", task_id=assignment["task_id"])
        except LeaseLost:
            self._notify("lease_lost", task_id=assignment["task_id"])
        finally:
            for task in (work, renewal):
                if not task.done():
                    task.cancel()
            await asyncio.gather(work, renewal, return_exceptions=True)

    async def renew_once(self, assignment):
        try:
            response = await self._post(self.coordinator_url, "/renew", self._identity(assignment), self.rpc_timeout)
            if response.status_code != 200:
                raise LeaseLost(f"续租失败: HTTP {response.status_code}")
        except (httpx.TransportError, TimeoutError) as exc:
            raise LeaseLost("续租通信失败") from exc

    async def renew_loop(self, assignment):
        while True:
            await asyncio.sleep(self.renew_interval)
            await self.wait_gate()
            await self.renew_once(assignment)

    async def execute(self, assignment):
        await self.pause_point("after_claim", assignment)
        data, kind = assignment["input"], assignment["kind"]
        duration = data.get("duration", 0)
        await asyncio.sleep(duration / 2)
        await self.pause_point("mid_compute", assignment)
        await asyncio.sleep(duration / 2)
        await self.wait_gate()
        if kind == "prepare":
            return {"documents": data.get("documents") or [f"{data['subject']}：材料 {i}" for i in range(1, 4)]}
        if self.backend == "deepseek" and kind in ("analyze", "summarize"):
            return await self.execute_model(assignment)
        if kind == "analyze":
            return {"text": f"{data['subject']}：{assignment['step_id']} 的分析",
                    "producer_epoch": assignment["epoch"], "source_count": len(data["deps"]["prepare"]["documents"])}
        if kind == "summarize":
            return {"report": {"title": data["subject"],
                               "content": "\n".join(data["deps"][s]["text"] for s in sorted(data["deps"]))}}
        if kind == "archive":
            return await self.archive(assignment)
        raise FatalError(f"未知步骤能力: {kind}")

    async def model_json(self, instruction, payload, fields):
        """Record every model attempt, including errors, without recording authentication."""
        started, status, audit = time.monotonic_ns(), "cancelled", {}
        try:
            result = await self._model_json(instruction, payload, fields, audit)
            status = "success"
            return result
        except (RetryableError, FatalError) as exc:
            status = type(exc).__name__
            audit["error"] = str(exc)
            raise
        finally:
            self._record("model", started, operation=self.model, status=status, detail=audit)

    async def _model_json(self, instruction, payload, fields, audit):
        example = {field: f"这里填写{field}文本" for field in fields}
        request = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": instruction + "\n只输出一个 JSON 对象，不加 Markdown。JSON 格式示例：" + encode(example)},
                {"role": "user", "content": encode(payload)},
            ],
            "response_format": {"type": "json_object"},
            "thinking": {"type": "disabled"},
            "stream": False,
            "max_tokens": self.max_model_tokens,
        }
        audit["request"] = request
        audit["started_utc"] = __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat()
        try:
            async with asyncio.timeout(self.model_timeout):
                response = await self.client.post(self.model_base_url + "/chat/completions", json=request,
                                                  headers={"Authorization": f"Bearer {self.api_key}"},
                                                  timeout=self.model_timeout)
        except (httpx.TransportError, TimeoutError) as exc:
            raise RetryableError("模型请求超时或连接失败；检查网络、基础地址和 model_timeout") from exc
        status = response.status_code
        audit["http_status"] = status
        try:
            audit["response"] = response.json()
        except ValueError:
            audit["response_text"] = response.text
        if status == 429 or status == 408 or status >= 500:
            raise RetryableError(f"模型服务暂时不可用（HTTP {status}），由步骤重试处理")
        if status != 200:
            hints = {401: "API Key 认证失败，请更新本地配置中的 api_key 或 DEEPSEEK_API_KEY",
                     402: "DeepSeek 账户余额不足", 403: "模型访问权限不足",
                     404: "模型名或基础地址不存在，请核对 --model 和 --model-base-url",
                     400: "模型请求格式不受支持", 422: "模型参数无效"}
            raise FatalError(f"模型请求失败（HTTP {status}）：{hints.get(status, '请核对模型服务配置')}")
        try:
            envelope = response.json()
            choice = envelope["choices"][0]
            if choice.get("finish_reason") == "length":
                raise RetryableError("模型输出被截断，请增大 --max-model-tokens")
            content = choice["message"]["content"]
            if not isinstance(content, str) or not content.strip():
                raise RetryableError("模型返回空内容，请调整提示或重试")
            result = json.loads(content)
            if not isinstance(result, dict) or any(not isinstance(result.get(k), str) or not result[k].strip() for k in fields):
                raise RetryableError("模型 JSON 缺少预期的非空文本字段")
            usage = envelope.get("usage", {})
            metadata = {"model": self.model, "usage": {k: v for k, v in usage.items()
                        if isinstance(v, int) and not isinstance(v, bool) and v >= 0}}
            return {k: result[k] for k in fields}, metadata
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            raise RetryableError("模型响应不是有效的 Chat Completions JSON，请检查接口与输出格式") from exc

    async def execute_model(self, assignment):
        data = assignment["input"]
        if assignment["kind"] == "analyze":
            documents = data["deps"]["prepare"]["documents"]
            direction = "任务执行与故障恢复" if assignment["step_id"] == "analyze_a" else "并发一致性与重复副作用"
            result, metadata = await self.model_json(
                "你是研究分析员。只依据给定材料，围绕指定方向给出约150字中文分析；材料不足时明确说明。",
                {"subject": data["subject"], "direction": direction, "documents": documents}, ("text",))
            return {**result, "producer_epoch": assignment["epoch"], "source_count": len(documents), **metadata}
        result, metadata = await self.model_json(
            "你是报告汇总员。综合两份分析写一份简明中文报告，正文约300字，保持事实与建议的区别。",
            {"subject": data["subject"], "analyses": {key: value["text"] for key, value in data["deps"].items()}},
            ("title", "content"))
        return {"report": result, **metadata}

    async def archive(self, assignment):
        body = {"task_id": assignment["task_id"], "step_id": "archive", "epoch": assignment["epoch"],
                "logical_call_id": f"{assignment['task_id']}:archive:archive_report:0",
                "report": assignment["input"]["report"]}
        try:
            response = await self._post(self.tool_url, "/apply", body, self.tool_timeout)
        except (httpx.TransportError, TimeoutError) as exc:
            raise RetryableError("归档请求超时或连接失败") from exc
        if response.status_code >= 500:
            raise RetryableError("TOOL_TEMPORARY_FAILURE")
        if response.status_code == 409:
            if response.json().get("code") == "LEASE_LOST":
                raise LeaseLost("工具拒绝旧执行代次")
            raise FatalError(response.json().get("code", "PAYLOAD_CONFLICT"))
        if response.status_code != 200:
            raise FatalError(f"归档请求无效: HTTP {response.status_code}")
        return response.json()["result"]

    async def wait_gate(self):
        if self.control:
            while not self.control["gate"].is_set():
                await asyncio.sleep(.02)

    async def pause_point(self, point, assignment, payload=None):
        control = self.control
        if not control:
            return
        recovery = control.get("mode") == "recovery" and assignment["kind"] != "archive"
        if recovery:
            should_pause = point == "after_claim" or (point == "mid_compute" and assignment.get("_fault", False))
        else:
            should_pause = (assignment["task_id"] not in self.paused_tasks and point == control.get("pause_point") and
                            assignment["step_id"] == control.get("pause_step", "analyze_a"))
        if not should_pause:
            return
        self.paused_tasks.add(assignment["task_id"])
        control["gate"].clear()
        self._notify("pause", point=point, assignment=assignment, payload=payload)
        await self.wait_gate()
        if recovery and point == "after_claim":
            while True:
                try:
                    command = control["commands"].get_nowait()
                    if tuple(command.get("key", ())) == (assignment["task_id"], assignment["step_id"], assignment["epoch"]):
                        break
                except queue.Empty:
                    await asyncio.sleep(.01)
            if command.get("abort"):
                raise LeaseLost("实验用例已结束")
            assignment["_fault"] = command["fail"]


def run_agent(config, control=None):
    config = dict(config)
    directory = config.pop("telemetry_dir", None)
    recorder = Recorder(directory, "agent") if directory else None
    try:
        asyncio.run(AgentWorker(**config, control=control, recorder=recorder).run())
    finally:
        if recorder:
            recorder.close()


async def check_model(config):
    worker = AgentWorker(**config)
    try:
        result, metadata = await worker.model_json(
            "你正在做 API 连通性测试。请在 text 字段仅返回“连接成功”。", {"test": "connection"}, ("text",))
        return {"ok": True, "message": result["text"], **metadata}
    finally:
        await worker.client.aclose()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coordinator", default="http://127.0.0.1:8000")
    parser.add_argument("--tool", default="http://127.0.0.1:8001")
    parser.add_argument("--capabilities", default="prepare,analyze,summarize,archive")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--poll-interval", type=float, default=.05)
    parser.add_argument("--renew-interval", type=float)
    parser.add_argument("--tool-timeout", type=float)
    parser.add_argument("--rpc-timeout", type=float)
    parser.add_argument("--backend", choices=["mock", "deepseek"], default="mock")
    parser.add_argument("--model", help="模型名；覆盖本地配置和 DEEPSEEK_MODEL")
    parser.add_argument("--model-base-url", help="模型基础地址；覆盖本地配置和 DEEPSEEK_BASE_URL")
    parser.add_argument("--model-config", help="模型 JSON 配置；默认读取脚本同目录的 deepseek.local.json")
    parser.add_argument("--model-timeout", type=float, default=60)
    parser.add_argument("--max-model-tokens", type=int, default=1200)
    parser.add_argument("--check-model", action="store_true", help="只检查真实模型连接，不领取本地任务")
    args = parser.parse_args()
    config = {"coordinator_url": args.coordinator, "tool_url": args.tool,
              "capabilities": args.capabilities.split(","), "concurrency": args.concurrency,
              "poll_interval": args.poll_interval,
              "renew_interval": args.renew_interval, "tool_timeout": args.tool_timeout,
              "rpc_timeout": args.rpc_timeout, "backend": args.backend, "model": args.model,
              "model_base_url": args.model_base_url, "model_timeout": args.model_timeout,
              "max_model_tokens": args.max_model_tokens, "model_config": args.model_config}
    if args.check_model and args.backend != "deepseek":
        parser.error("--check-model 需要同时指定 --backend deepseek")
    try:
        if args.check_model:
            print(encode(asyncio.run(check_model(config))))
        else:
            run_agent(config)
    except (ValueError, RetryableError, FatalError) as exc:
        parser.exit(1, f"启动/检查失败：{exc}\n")
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

# 多 Agent 可靠执行中间件

四个 Python 脚本实现固定菱形工作流、步骤检查点、租约接管、执行代次校验和工具端事务去重。Agent 可选择 Mock 或 DeepSeek；协调器和归档工具在本地运行，状态和业务结果分别存入两个 SQLite 数据库。

## 仓库结构

```text
.
├── coordinator.py
├── agent.py
├── tool.py
├── experiments.py
├── requirements.txt
└── README.md
```

四个脚本放在同一目录，测试和故障注入入口包含在 experiments.py 中。运行时自动创建数据库与实验输出；使用 DeepSeek 时，在本地另行创建 deepseek.local.json。

## 安装

需要 Python 3.11 及以上版本，已验证环境为 Windows、Python 3.12.14。以下命令使用 PowerShell，无需激活虚拟环境。

克隆仓库或下载 ZIP 并解压，在包含上述文件的目录打开 PowerShell，执行：

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
$env:PYTHONIOENCODING = 'utf-8'
```

requirements.txt 固定 FastAPI、Uvicorn、HTTPX 和 Matplotlib 的依赖版本；SQLite、asyncio 和 unittest 使用 Python 标准库。

## 单元测试与故障回归

```powershell
.\.venv\Scripts\python.exe experiments.py unit --output output/unit
.\.venv\Scripts\python.exe experiments.py regression --output output/regression-new
```

`unit` 使用标准库 unittest，集中运行 28 项测试，结果写入 `test_results.json`。覆盖原有事务与租约机制，以及本地配置、模型鉴权、结构化响应、错误分类和长模型请求期间持续续租。测试使用独立配置，避免读取用户真实密钥。

`regression` 使用真实 HTTP 和独立进程验证：

| 场景 | 检查内容 |
| --- | --- |
| normal | 两个分析步骤完成后才汇总，最后归档一次 |
| crash | 终止 Agent 后接管，已完成 prepare 不重新执行 |
| response_loss | 工具已提交后让首个响应超时，重试复用业务结果；更换内容返回参数冲突 |
| stale | 捕获后终止旧 Agent，只重放一次旧结果；严格模式拒绝旧代次 |
| coordinator_restart | max_retries=0 的最后一次尝试被中断后仍可恢复；保存的步骤结果保持不变 |

同一目录已有实验数据库时，命令会要求换一个新输出目录，保留已有结果。

## 快速开始与 DeepSeek 接入

完成安装后，在项目目录运行以下命令。

**第一步：先跑不调用模型的本地演示。**

```powershell
.\.venv\Scripts\python.exe experiments.py demo --backend mock --output output/mock_demo_01
```

看到 `SUCCEEDED backend=mock` 和 `reports archived: 1`，表示 Python 环境、本地 HTTP、SQLite 和工作流已经连通。程序会自动启动并关闭协调器、工具服务和一个 Agent，无需手动打开三个终端。

**第二步：创建本地配置文件，并独立检查模型。**

在 [DeepSeek 平台](https://platform.deepseek.com/)创建 API Key。在 agent.py 所在目录新建 `deepseek.local.json`，使用 UTF-8 编码保存以下内容，并将 api_key 替换为自己的密钥：

```json
{
  "api_key": "在这里填写你的 API Key",
  "model": "deepseek-flash",
  "base_url": "https://api.deepseek.com"
}
```

保存后直接运行：

```powershell
.\.venv\Scripts\python.exe agent.py --backend deepseek --check-model
```

成功时输出包含 `"ok":true`、模型名称、响应文本和 token 用量。该命令只发一次模型请求，不要求本地服务已经启动。后续启动自动读取文件，无需每次输入密钥。

默认配置相对于 agent.py 所在目录定位，与终端当前目录无关；支持 UTF-8 或带 BOM 的 UTF-8。配置在启动时读取，修改后重新启动 Agent 或演示命令。

密钥文件保留在本地。使用 Git 管理项目时，建议将以下内容加入本地 .gitignore：

```gitignore
.venv/
__pycache__/
output/
/deepseek.local.json
```

也可以通过 `--model-config .\other-model.json` 指定其他文件，模型检查和 demo 命令均支持该参数。显式指定的相对路径以命令启动目录为基准。显式的 `--model`/`--model-base-url` 优先于文件；文件中的非空值优先于环境变量，随后使用代码默认值。api_key 留空时兼容读取 DEEPSEEK_API_KEY。

示例模型名与代码默认值一致，可根据账户可用模型修改。接口格式参见 [DeepSeek 文档](https://api-docs.deepseek.com/)。

**第三步：运行带真实模型的完整任务。**

```powershell
.\.venv\Scripts\python.exe experiments.py demo --backend deepseek --ttl 5 --case-timeout 300 --output output/deepseek_demo_01 --subject '多 Agent 容错研究' --document '任务分为多个步骤，每一步成功后保存结果。' --document '节点可能崩溃，工具请求可能超时并被重试。'
```

正常成功且没有重试时，每个任务调用模型 3 次：分析 A、分析 B、汇总。prepare 使用你提供的材料，archive 写本地数据库。故障重试会增加调用次数。材料通过 `--document` 提供，可重复指定；prepare 不自动联网检索。

完成时，终端显示 `SUCCEEDED backend=deepseek`，并输出报告文件路径。查看报告：

```powershell
Get-Content -LiteralPath 'output/deepseek_demo_01/report.json' -Raw -Encoding utf8
```
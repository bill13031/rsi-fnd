# RSI-FND 单 Agent 实验入口

本分支实现 `FNDAgent`：DIRECT 是不可变锚点，FACTOR 是按需调用的无标签工具，最终由同一个 Agent 提交 keep/revise。该入口用于研究流程与后续受控实验，不代表已经取得真实性能提升。

## 运行

服务器需保留原项目的 `phase0_io.py`，并安装现有 OpenAI 兼容客户端依赖。

```bash
python3 -m rsi_fnd.agent_runner \
  --data /path/to/dev.jsonl \
  --frames /path/to/frames \
  --factors rsi_fnd/high_importance_factors.csv \
  --fields title,ocr,asr \
  --dataset FakeSV \
  --model /path/to/model \
  --model-revision YOUR_REVISION \
  --base-url http://localhost:8000/v1 \
  --cache /path/to/factor_cache.sqlite \
  --output /path/to/agent_run \
  --label-map '{"0":"real","1":"fake"}'
```

`--label-map` 可选，仅在运行结束后进行离线评估；标签不会进入 Agent 输入或 traces。请按真实数据标注定义填写，不能猜测映射。

常用实验参数：

- `--limit 4`：小规模流程检查。
- `--max-factor-attempts 6 --max-total-inference-calls 16`：默认六项核心 eligible universe 的逻辑因子预算与总实际调用预算；完整修订路径通常需要 15 次新鲜调用。
- `--max-format-retries 1`：每个结构化输出最多额外重试一次。
- `--no-early-stop`：禁用能力闭包早停，用于对照；Agent 主动 keep、直接冲突和硬预算仍可合法停止。
- `--retry-errors`：显式重跑 traces 中已有错误样本；默认不自动重跑。
- `--no-resume`：追加新记录而不是跳过已有样本，通常应优先使用新输出目录。
- `--no-fsync`：牺牲部分崩溃安全性换取写入速度；默认每次写入都 flush 并 fsync。
- `--dry-run`：只检查输入、配置、注册表与预算，不创建客户端或调用模型。

## 实时结果与续跑

- `traces.jsonl`：每完成或失败一个 sample 立即追加一行；进程异常不会清空之前结果。
- `manifest.json`：冻结输入、模型、能力配置、样本顺序和预算；配置变化时使用新输出目录。
- `agent_decision_cache.sqlite`：DIRECT、策略、最终动作和复核缓存。
- `--cache` 指定的数据库：独立 FACTOR 工具缓存。
- `metrics.json`：只有提供 `--label-map` 时才生成，由离线评估器事后连接标签。

续跑会读取既有 JSONL、核对无标签字段和有序帧字节指纹，再跳过已有样本。相同 ID 的输入发生变化时会记录错误而不是复用旧预测；文件存在坏行时会停止并要求修复或换新目录，不会静默覆盖历史。`--retry-errors` 会追加该样本的新行，读取指标时采用每个 ID 的最后一行。离线指标将 degraded/error 的最终回退预测计为 invalid，并单独报告 degraded 数量。

## 重试与预算语义

- JSON 提取、字段别名或 schema 校验失败：有界格式重试；保持相同逻辑请求身份，使重试成功后的结果可以缓存重放。
- API、网络、超时和响应协议异常：不自动重试；Agent 客户端 `max_retries=0`。
- 每次格式重试都计实际调用；缓存命中计逻辑操作但计零实际调用。
- 始终预留最终提交；复核没有剩余预算时保持 DIRECT。

## 验证

```bash
python3 -m unittest rsi_fnd.test_base rsi_fnd.test_agent
python3 verifier/v1/verify.py
```

测试全部使用内存/临时目录 mock，不访问真实模型或数据集。版本化验收标准位于 `verifier/`，每次验证记录追加到 `verifier/runs/`。

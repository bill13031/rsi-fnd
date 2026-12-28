# 单 Agent 实现验收标准 v1

创建时间：2026-12-27T03:47:00+0800

## 目标形态

- 在 `feature/single-agent-anchored-revision` 分支实现可运行的单个 `FNDAgent`，最终只有一个决策所有者。
- DIRECT 是不可变锚点；65 个 FACTOR 是按需、无真假标签权限的工具；最终仅保持或原子修订一次。
- 65 项能力配置精确覆盖冻结注册表，source/framing/editing/visual 不得单独发起修订。
- unknown、N/A、error、unclear、unresolved 和非法证据不得直接改变标签；同一底层 unit 的冲突解释整体失效。

## 用户明确要求的工程能力

1. 输出解析兼容纯 JSON、带语言标记的 Markdown fence、JSON 前后解释文字、常见字段别名；语义校验仍失败封闭。
2. 每个 sample 完成后立即向 JSONL 追加、flush 并 fsync；单样本异常写成错误记录且默认不中断其余样本；支持断点续跑。
3. 模型返回内容解析或 schema 不合格时，最多自动格式重试指定次数；模型/API 抛错不做自动重试，Agent 客户端底层重试为 0。
4. DIRECT、FACTOR、策略、格式重试、复核与最终提交统一计实际调用；缓存命中不重复计费；FACTOR 与决策缓存物理分离。

## 可重放与审计

- 运行视图只包含审计过的无标签字段及媒体，官方标签只能由离线评估器事后连接。
- operation 身份覆盖输入、DIRECT、策略版本、能力配置、eligible set、查询路径、全部工具事件、执行模式和最终动作；provenance mismatch 失败封闭。
- 严格 FACTOR schema 检查 factor/registry、核心 claim、观察、媒体引用和 unit ID；额外控制字段无控制效果。
- 提供仅使用 mock 的单元与端到端测试，不进行真实数据实验，不生成真实性能声明。

## 完成条件

- `python3 -m unittest rsi_fnd.test_base rsi_fnd.test_agent` 全部通过。
- `python3 verifier/v1/verify.py` 全部通过，确认分支、65 项覆盖、必要文件、用户三项要求及无真实性能声明。
- 每次验证命令的时间戳、命令、退出码和结果追加到 `verifier/runs/`。

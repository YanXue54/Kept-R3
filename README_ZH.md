# Kept R3（中文说明）

**零依赖纯本地十万轮对话记忆与检索引擎**
*（二维微块 SSD 按需换页 · 流式 K 路归并 BM25 压缩 · 中英双语 11 维认知精排 · 量化会话向量 · R3 物化视图 · ARVB 检索后上下文预算）*

[English README](./README.md) · [随附技术论文 PDF](./docs/Kept_R1_ARVB_Technical_Paper.pdf) · [ARVB 公开复现仓 (`kept-eval`)](https://github.com/YanXue54/kept-eval) · [十万轮实测报告](./benchmarks/scale100k_r3_pinnacle_summary.md)

> **分层开源与禁商声明（与随附论文严格对齐）**：
> - **Kept R1–R3 存储、索引、精排与物化视图引擎**（`src/` 除 `presentation.js` 外）：采用 **PolyForm Noncommercial License 1.0.0**（见 [LICENSE](./LICENSE)）。欢迎个人学习、学术研究、自由修改与非商用分发；**严禁未经作者书面授权用于任何商业用途（商业产品集成、收费 SaaS / API 或营利性部署）**。
> - **ARVB 检索后上下文预算层**（`src/core/presentation.js`）：采用 **MIT License**（见 [LICENSE-ARVB-MIT](./LICENSE-ARVB-MIT)），与随附技术论文及 [`YanXue54/kept-eval`](https://github.com/YanXue54/kept-eval) 保持完全一致。
> - **随附论文 PDF 与评测文档**（`docs/`、`benchmarks/`）：采用 **CC BY-NC 4.0**（见 [LICENSE-DOCS](./LICENSE-DOCS)）。

---

## 为什么开源 Kept R3？

大多数大模型记忆框架要么依赖繁重的外部基础设施（Docker、PostgreSQL、Qdrant/Milvus、本地 GPU 向量服务），要么在对话突破数万轮后出现退化：
- **小文件风暴与内存爆炸**：在普通笔记本上存 10 万轮对话时，单条文件或全量常驻内存极易卡死；
- **回复过长挤掉用户事实**：多轮对话中助手回复平均比用户长 5–12 倍，在固定 Token 上限下直接把关键事实挤出上下文；
- **跨会话实体散落与算术漂移**：计数、求和、日期间隔类问题在轻量推理模型上极易漏算或算错。

**Kept R3** 是 **100% 纯 Node.js（`>= 18`）、零 npm 外部依赖** 的完整本地记忆与检索引擎——无需 Docker、无需外部数据库、无需 GPU，就能在消费级笔记本上稳定管理 **100,000+ 轮** 长期对话。

*（说明：Kept 桌面端及其下一代商业神经感官底盘 **Z1 / E7** 采用完全不同的底层架构并保持闭源；本仓库将独立解耦的 **Kept R1–R3 完整记忆、存储、检索、物化视图与 ARVB 预算栈** 开放给社区与学术界。）*

---

## 核心特性（v3.2）

1. **有界内存存储与流式 K 路归并压缩**（`block_store.js`、`shard_postings.js`、`atomic_fs.js`）
   - 按月 `.pack` 字节偏移按需换页 + 有界只读 FD 句柄池（零小文件风暴、低系统调用开销）；
   - 自适应布隆过滤器 + 1-bit 多质心 Zone Map + **O(K) 内存流式 K 路归并 `compact()`** + 墓碑物理回收；
   - 基于 `Atomics.wait` 的零 CPU 空转退避原子落盘，兼容 Windows NTFS / Defender。
2. **中英双语 11 维精排 + 本地量化向量闭环**（`memory.js`、`tokenize.js`、`vector.js`）
   - 零依赖中英双语词干提取、字符 n-gram、相对时间表达解析；
   - 主类 `KeptR3` 直接接线 `QuantizedSessionIndex`（1-bit SWAR 内存预筛 + 磁盘 Int8 侧车），支持传入 `embedder` 回调与 `retrieveAsync()` 激活 Key 2C 混合检索通道；
   - 内置可插拔写路径方法 `ingestSession(turns, { extractor, embedder })` 与零依赖 OpenAI 兼容参考抽取器 `createOpenAiExtractor()`（带防截断分段与 `source_turn_ids` 溯源校验）。
3. **R3 物化视图与程序校核层**（`materialized_views.js`）
   - **`EntityTimelineIndex`**：精确 `df` 门控 + 复合实体优先 + Jaccard 去重，零冗余 Token 浪费；
   - **`DomainPreferenceLedger`**：10 大双语生活领域时效加权偏好台账 + 增量脏键批量排序；
   - **`ProgramAidedVerifier`**：结构化证据去重 + 确定性 JS 计数、求和、日历天数差校核。
4. **严格对齐论文公式 (1) 的 ARVB 层**（`presentation.js`，**MIT 协议**）
   - `ShardedBlockStore` 增量维护全库 `roleStats` 并直接透传给 `packBudgetedTurns`，严格按论文公式 (1)（`n_user >= 8 ∧ n_asst >= 8 ∧ mu_asst >= 550 ∧ rho >= 2.0`）门控，自动旁路短对话与反向偏度代码日志。
5. **服务端非阻塞线程封装**（`worker_client.js`）
   - `KeptR3` 本身为同步嵌入式本地引擎（类似 SQLite）；服务端并发场景可直接使用内置 `KeptR3WorkerClient`（基于 Node 原生 `worker_threads`）把磁盘 I/O 移出主事件循环。

---

## 30 秒本地开跑与十万轮本地压测（无需任何 API Key）

```bash
git clone https://github.com/YanXue54/Kept-R3.git
cd Kept-R3
node examples/quickstart.js   # 30 秒开箱演示
npm test                      # 离线全链路回归测试套件
npm run bench                 # 20,000 轮合成非对称对话一键压测
npm run bench:100k            # 100,000 轮本地规模压测
npm run audit                 # 零闭源泄露 / 零依赖安全审计
```

---

## 实证结果与随附论文

### 1. 随附完整技术论文（ARVB 经同行级统计检验结果）

完整 33 页实证论文见 **[`docs/Kept_R1_ARVB_Technical_Paper.pdf`](./docs/Kept_R1_ARVB_Technical_Paper.pdf)**，公开预注册脚本与日志见 **[`YanXue54/kept-eval`](https://github.com/YanXue54/kept-eval)**：
- **LongMemEval\_S 稠密检索池（`n=400`，3,600 Token 上限）**：三轮 ARVB 均值 **84.50% ± 1.25%**，超过 Raw 截断（62.75%）、Raw 跳过填充（67.75%）与保留头部的 GPU **LLMLingua-2**（75.50%，单轮配对 +7.75 点 / 三轮均值 +9.00 点），且阶段延迟低 **251 倍**（仅 1.91 ms 纯 CPU）；
- **未见新基准 `PersonaMem-v2`（`n=200`，Holm 校正 `m=43`）**：锁定 ARVB 将三轮 `DeepSeek-Flash` 从 **41.17% 提至 48.83%**（+7.67 点，`p_pool43 = 0.0225`）；
- **负结果与边界**：CodeMemo 153/153 反向偏度查询自动旁路（避免 -10.68 点回退），并如实记录宽预算（`B >= 6,000`）与中等推理模型边界。

### 2. 十万轮长对话档案实测分工（`benchmarks/`，`n = 100`，`deepseek-flash`）

下表客观区分 **R2+ 分页底盘 + L2 事实架构** 与 **R3 物化视图** 的各自贡献：

| 方案（100,000 轮实测） | 端到端准确率（95% CI） | 空白回答 | 检索命中（单金 / 全金） | 平均 Token | 每百题成本 | 统计说明 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Flat Dense (~25% 基线) / Flat BM25 (~51% 基线) | — | — | — | — | — | R3 Wide-6500 对比 Flat Dense **+56 净挽回**（`p < 1e-10`），对比 Flat BM25 **+30 净挽回**（`p = 1e-6`） |
| Kept R2+ 分页存储 + L2/L1（3,500 上限） | 80.00% `[71.12%, 86.66%]` | 4 | 95.8% / 86.3% | 3,465 | ¥0.94 | 从 Flat 跃升至 80% 的主力来自 R2+ 分页底盘与 L2 架构 |
| **Kept R3 Wide-6500** *(叠加物化视图)* | **81.00%** `[72.22%, 87.49%]` | **0** | **97.89% / 93.68%** | 5,865 | ¥1.48 | **全金检索命中率 +7.4 pt（86.3%→93.7%）**、空白回答清零；对比 R2+ 的端到端增量（80%→81%，`p = 1.0`）受限于当前小模型阅读器合成能力，在 `n=100` 下尚未显著 |
| Kept R3 Free-Form *(紧凑预算)* | 78.00% `[68.93%, 85.00%]` | 0 | 97.89% / 92.63% | 3,652 | ¥1.07 | 对比 Flat Dense +53 净挽回（`p < 1e-10`） |
| Kept R3 + Full-Session Map-Reduce *（负结果对照）* | 75.00% `[65.70%, 82.45%]` | 0 | 97.89% / 93.68% | 3,972 | ¥2.01 | 对比 Wide-6500 `p = 0.0771`（过度过滤回退，如实保留） |

---

## 商业授权与联系

Kept R1–R3 存储与检索引擎仅限**非商业用途**（`src/core/presentation.js` 的 ARVB 模块单独采用 MIT 协议）；如需商业授权或学术合作，请联系作者 **张广金（Guangjin Zhang）**：`yxue96753@gmail.com`。

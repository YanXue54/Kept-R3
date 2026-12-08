# Kept R3（中文说明）

**零依赖纯本地十万轮对话记忆与检索引擎**
*（二维微块 SSD 按需换页 · 中英双语 11 维认知精排 · R3 物化视图 · ARVB 检索后上下文预算 · JS 确定性算术校核）*

[English README](./README.md) · [随附技术论文 PDF](./docs/Kept_R1_ARVB_Technical_Paper.pdf) · [十万轮实测报告](./benchmarks/scale100k_r3_pinnacle_summary.md)

> **开源与禁商声明**：本仓库全部源代码采用 **PolyForm Noncommercial License 1.0.0**（见 [LICENSE](./LICENSE)）开源。欢迎个人学习、高校/机构学术研究、论文复现、自由二次修改与非商业分发；**严禁未经作者书面授权将本项目代码用于任何商业用途（包括商业产品集成、收费 SaaS / API 托管、商业陪伴/Agent 平台或营利性生产部署）**。随附论文 PDF 与评测文档采用 **CC BY-NC 4.0**（见 [LICENSE-DOCS](./LICENSE-DOCS)）。如需商业授权，请联系作者：`yxue96753@gmail.com`。

---

## 为什么开源 Kept R3？

大多数大模型记忆框架要么依赖繁重的外部基础设施（Docker、PostgreSQL、Qdrant/Milvus、本地 GPU 向量服务），要么在对话突破数万轮后出现严重退化：
- **小文件风暴与内存爆炸**：在普通笔记本上存 10 万轮对话时，单条文件或全量常驻内存极易卡死；
- **回复过长挤掉用户事实**：多轮对话中助手回复平均比用户长 5–12 倍，在固定 Token 上限下直接把关键事实挤出上下文；
- **跨会话实体散落与算术漂移**：计数、求和、日期间隔类问题在轻量推理模型上极易漏算或算错。

**Kept R3** 是 **100% 纯 Node.js（`>= 18`）、零 npm 外部依赖** 的完整本地记忆与检索引擎——无需 Docker、无需外部数据库、无需 GPU，就能在消费级笔记本上稳定管理 **100,000+ 轮** 长期对话。

*（说明：Kept 桌面端及其下一代商业神经感官底盘 **Z1 / E7** 采用完全不同的底层架构并保持闭源；本仓库将独立解耦的 **Kept R1–R3 完整记忆、存储、检索、物化视图与 ARVB 预算栈** 完整开放给社区与学术界使用。）*

---

## 完整四层架构

1. **本地存储与 SSD 按需换页层**（`src/core/block_store.js`、`shard_postings.js`、`atomic_fs.js`）
   - 按月物理 `.pack` 字节偏移按需换页（根治 Windows NTFS 小文件风暴）；
   - 自适应 256B–4KB 布隆过滤器 + 1-bit 多质心 Zone Map（内存中每块仅约 1.2 KB 头部）；
   - 有界 LRU 内存治理器 + 软删除墓碑掩码（永不物理抹除原始历史）+ 崩溃安全原子落盘。
2. **中英双语 11 维精排与本地向量层**（`src/core/memory.js`、`tokenize.js`、`vector.js`、`vault.js`）
   - 零依赖中英双语词干提取、字符 n-gram、相对时间表达解析；
   - 四钥超大规模路由（热记忆核心 → 实体倒排 → Zone Map 并集路由 → 自动回退扩展）；
   - 11 维认知精排（BM25 + 邻句上下文 + 主体意图 + 时序更新 + MMR 去聚簇）与可选本地 `int8/float32` 向量索引。
3. **R3 物化视图与程序校核层**（`src/core/materialized_views.js`）
   - **`EntityTimelineIndex`**：零 LLM 写入成本，基于精确语料文档频率（`2 <= df <= 42`）门控，拉齐同一实体跨会话完整时间线；
   - **`DomainPreferenceLedger`**：覆盖 10 个中英双语生活领域的时效加权偏好台账，挽救零字面重合的推荐/偏好查询；
   - **`ProgramAidedVerifier`**：结构化证据去重 + 确定性 JS 计数、求和、精确日历天数差校核。
4. **ARVB 检索后上下文预算层**（`src/core/presentation.js`）
   - 1.91 ms 确定性 CPU 裁剪（角色非对称保护 `alpha=1.15` + 词法封顶 `gamma=0.03` + 助手窗口 `L=460`）；
   - 外层正偏度门控自动旁路反向偏度代码库（避免回退）。

---

## 30 秒本地开跑（无需任何 API Key）

```bash
git clone https://github.com/YanXue54/kept-r3.git
cd kept-r3
node examples/quickstart.js
npm test
npm run audit
```

---

## 真实实测数据与随附论文

### 1. 十万轮真实长对话规模实测（`100,000 Turns`, `n = 100`, `deepseek-flash`）

完整存档见 [`benchmarks/`](./benchmarks/)：

| 方案（100,000 轮实测） | 端到端准确率（95% CI） | 检索命中（单金 / 全金） | 平均 Token | 每百题成本 | 配对 McNemar（对比 Flat Dense） |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Kept R3 Wide-6500** | **81.00%** `[72.22%, 87.49%]` | **97.89% / 93.68%** | 5,865 | ¥1.48 | **+56 净挽回**（`p < 1e-10`） |
| Kept R2+ Full L2+L1（3,500 上限） | 80.00% `[71.12%, 86.66%]` | 95.8% / 86.3% | 3,465 | ¥0.94 | — |
| Kept R3 Free-Form（3,652 均长） | 78.00% `[68.93%, 85.00%]` | 97.89% / 92.63% | 3,652 | ¥1.07 | **+53 净挽回**（`p < 1e-10`） |
| Kept R3 + Full-Session Map-Reduce *（负结果对照）* | 75.00% `[65.70%, 82.45%]` | 97.89% / 93.68% | 3,972 | ¥2.01 | — |

*（对比 10 万轮 Flat BM25：Kept R3 Wide-6500 实现 **+30 净挽回**，`p = 0.000001`。）*

### 2. 随附完整技术论文（v3.1）

仓库内直接附带完整 33 页实证论文 **[`docs/Kept_R1_ARVB_Technical_Paper.pdf`](./docs/Kept_R1_ARVB_Technical_Paper.pdf)**（*Post-Retrieval Context Budgeting for Asymmetric Dialogue Logs: An Empirical Study Across Open Retrievers and Pre-Extracted Memory Stores*）：
- **LongMemEval_S 稠密检索池（`n=400`，3,600 Token 上限）**：三轮 ARVB 均值 **84.50% ± 1.25%**，超过 Raw 截断（62.75%）、Raw 跳过填充（67.75%）与保留头部的 GPU **LLMLingua-2**（75.50%），且延迟低 **251 倍**（仅 1.91 ms CPU）；
- **未见新基准 PersonaMem-v2（`n=200`，Holm 校正 `m=43`）**：锁定 ARVB 将三轮 DeepSeek-Flash 从 **41.17% 提至 48.83%**（+7.67 点，`p_pool43 = 0.0225`）；
- **诚实边界**：CodeMemo 153/153 反向偏度查询自动旁路（避免 -10.68 点回退），并完整报告宽预算（`B >= 6,000`）与中等推理模型遗忘撤销等负结果边界。

---

## 商业授权与联系

本项目仅限**非商业用途**；如需商业授权或学术合作，请联系作者 **张广金（Guangjin Zhang）**：`yxue96753@gmail.com`。

# Kept R3

**Zero-Dependency Local Conversational Memory & Retrieval Engine**
*(2D Micro-Block SSD Paging · Bilingual 11-Dim Cognitive Ranking · R3 Materialized Views · ARVB Context Budgeting · Program-Aided Verification)*

[中文文档 (README_ZH.md)](./README_ZH.md) · [Technical Paper (PDF)](./docs/Kept_R1_ARVB_Technical_Paper.pdf) · [100K-Turn Benchmarks](./benchmarks/scale100k_r3_pinnacle_summary.md)

> **License Notice (Non-Commercial Only):** All source code in this repository is released under the **PolyForm Noncommercial License 1.0.0** ([LICENSE](./LICENSE)). Personal study, academic research, benchmark reproduction, modification, and non-commercial redistribution are freely permitted. **Commercial use, commercial SaaS hosting, or commercial product integration is strictly prohibited without prior written authorization from the author.** Paper PDF and benchmark archives are licensed under **CC BY-NC 4.0** ([LICENSE-DOCS](./LICENSE-DOCS)).

---

## Why Kept R3?

Most LLM memory frameworks either require heavy external infrastructure (Docker, PostgreSQL, Qdrant/Milvus, local GPU embeddings) or collapse when chat histories grow past tens of thousands of turns:
- **Small-file storms & RAM blowup** when storing 100,000+ turns on consumer laptops;
- **Assistant verbosity eviction** under tight token caps (assistant replies run 5x–12x longer than short user facts);
- **Scattered cross-session entities & arithmetic drift** on counting, summation, and calendar day-delta queries.

**Kept R3** is a **100% pure Node.js (`>= 18`), zero-npm-dependency** local memory & retrieval stack engineered to scale personal conversational logs to **100,000+ turns** on an ordinary laptop without Docker, external databases, or mandatory GPU services.

*(Note: Kept's next-generation commercial sensory/cognitive engine **Z1 / E7** and desktop application use a separate architecture and remain closed-source. This repository open-sources the complete, self-contained **Kept R1–R3** storage, indexing, retrieval, materialized-view, and ARVB budgeting stack for open research and personal hacking.)*

---

## Architecture Overview

```text
User / Assistant Turns & Atomic Facts
        │
        ├──► 1. Storage & Demand-Paging (`src/core/block_store.js`, `shard_postings.js`, `atomic_fs.js`)
        │       • Monthly `.pack` byte-offset SSD paging (zero small-file storms)
        │       • 256B–4KB adaptive Bloom filters + 1-bit Multi-Centroid Zone Maps
        │       • Bounded LRU RAM Governor + non-destructive tombstone masking
        │
        ├──► 2. Bilingual 11-Dim Ranking & Optional Vectors (`src/core/memory.js`, `tokenize.js`, `vector.js`)
        │       • Zero-dependency ZH + EN stemmer, char n-grams & relative-date parser
        │       • 4-Key Hyper-Scale Router (Hot Core → Entity Index → Zone Map → Fallback)
        │       • 11-dim cognitive reranker (BM25, neighbor context, subject, temporal, MMR)
        │
        ├──► 3. R3 Materialized Views (`src/core/materialized_views.js`)
        │       • EntityTimelineIndex: exact corpus df-gated cross-session timelines (¥0 write LLM)
        │       • DomainPreferenceLedger: 10 bilingual life domains with recency weighting
        │       • ProgramAidedVerifier: deterministic JS count / sum / calendar day-delta reconciliation
        │
        └──► 4. ARVB Post-Retrieval Context Budgeting (`src/core/presentation.js`)
                • 1.91 ms deterministic CPU transform (alpha=1.15, gamma=0.03, L=460)
                • Forward-skew gate prevents regressions on reverse-skew coding logs
                • Pairwise calendar math & lean scaffold assembly
```

---

## 30-Second Quickstart (Zero API Keys Required)

```bash
git clone https://github.com/YanXue54/kept-r3.git
cd kept-r3
node examples/quickstart.js
npm test
```

### Minimal SDK Usage

```js
const { KeptR3 } = require('./src');

const mem = new KeptR3({ dataDir: './my-memory' });

// 1. Append verbatim dialogue turns into monthly .pack micro-blocks + BM25 postings
mem.addTurns([
  { sessionId: 's1', date: '2026-01-14', role: 'user', text: 'I bought a Sony A7IV for $2499.', entities: ['Sony A7IV'] },
  { sessionId: 's2', date: '2026-03-02', role: 'user', text: 'Took my Sony A7IV to Kyoto.', entities: ['Sony A7IV', 'Kyoto'] }
], { flush: true });

// 2. Index structured facts & preferences into R3 Materialized Views
mem.addFacts([
  { sessionId: 's1', date: '2026-01-14', fact: 'Bought Sony A7IV ($2499).', entities: ['Sony A7IV'] },
  { sessionId: 's2', date: '2026-03-02', fact: 'Photographed Kyoto with Sony A7IV.', entities: ['Sony A7IV'] },
  { sessionId: 's2', date: '2026-03-02', kind: 'preference', fact: 'Prefers pour-over dark roast coffee.' }
]);

// 3. Retrieve + Expand Timelines + ARVB Token Budgeting
const out = mem.retrieve('What is my history with Sony A7IV?', { budgetTokens: 3600 });
console.log(out.context);

// 4. Deterministic JS Verification for Counting / Sum / Calendar Day-Deltas
const checked = mem.verifyAnswer(llmStructuredJsonString);
```

---

## Verified Empirical Results

### 1. 100,000 Real Turns Scale Benchmark (`n = 100`, `deepseek-flash` Reader)

Full archived summaries are in [`benchmarks/`](./benchmarks/):

| System Arm @ 100,000 Turns | Accuracy (95% Wilson CI) | Ret-Hit (Single / All-Gold) | Avg Tokens | Cost / 100q | Paired McNemar vs. Flat Dense |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Kept R3 Wide-6500** (`scale100k_r3_pinnacle`) | **81.00%** `[72.22%, 87.49%]` | **97.89% / 93.68%** | 5,865 | ¥1.48 | **+56 net** (`p < 1e-10`) |
| Kept R2+ Full L2+L1 (`3,500` cap) | 80.00% `[71.12%, 86.66%]` | 95.8% / 86.3% | 3,465 | ¥0.94 | — |
| Kept R3 Free-Form (`3,652` avg tok) | 78.00% `[68.93%, 85.00%]` | 97.89% / 92.63% | 3,652 | ¥1.07 | **+53 net** (`p < 1e-10`) |
| Kept R3 + Full-Session Map-Reduce *(negative finding)* | 75.00% `[65.70%, 82.45%]` | 97.89% / 93.68% | 3,972 | ¥2.01 | — |

*(vs. Flat BM25 @ 100k: Kept R3 Wide-6500 achieves **+30 net rescued**, `p = 0.000001`.)*

### 2. Post-Retrieval Context Budgeting Paper (`ARVB`, Accompanying PDF)

Included directly in this repository: **[`docs/Kept_R1_ARVB_Technical_Paper.pdf`](./docs/Kept_R1_ARVB_Technical_Paper.pdf)** — *"Post-Retrieval Context Budgeting for Asymmetric Dialogue Logs: An Empirical Study Across Open Retrievers and Pre-Extracted Memory Stores"*:
- **LongMemEval_S dense pools (`n = 400`, 3,600-token cap)**: Three-run ARVB averages **84.50% ± 1.25%** (83.25% Run 1), beating Raw stop-on-overflow (62.75%), Raw skip-to-fit (67.75%), and header-preserved GPU **LLMLingua-2** (75.50%) at **251x lower latency** (1.91 ms CPU).
- **Out-of-sample PersonaMem-v2 (`n = 200`, pooled Holm `m = 43`)**: Locked ARVB lifts three-run DeepSeek-Flash from **41.17% → 48.83%** (+7.67 pts, `p_pool43 = 0.0225`).
- **Honest Boundaries & Negative Results**: Skew gate cleanly bypasses 153/153 reverse-skew CodeMemo queries (preventing a -10.68 pt drop); gains vanish under wide caps (`B >= 6,000`), turn-level indexing, or non-thinking decoding.

---

## Repository Structure

```text
kept-r3/
├── src/
│   ├── index.js                      # High-level KeptR3 SDK + full core exports
│   ├── index.d.ts                    # TypeScript declarations
│   └── core/
│       ├── block_store.js            # 2D micro-block .pack SSD paging + Bloom + 1-bit Zone Maps
│       ├── shard_postings.js         # Disk-backed sharded BM25 inverted posting index
│       ├── materialized_views.js     # R3: EntityTimelineIndex, DomainPreferenceLedger, ProgramAidedVerifier
│       ├── presentation.js           # ARVB context budgeting + calendar math + lean assembler
│       ├── memory.js                 # 5-layer decay + 11-dim bilingual cognitive reranker
│       ├── vault.js                  # Lightweight single-vault lossless verbatim store
│       ├── vector.js                 # Local float32/int8 vector index + optional embed/rerank client
│       ├── evolution.js              # Non-destructive fact folding & preference drift
│       ├── tokenize.js               # Zero-dependency ZH + EN stemmer & temporal parser
│       └── atomic_fs.js              # Crash-safe atomic JSON / JSONL persistence
├── examples/quickstart.js            # 30-second offline end-to-end demo
├── test/test_r3_stack.js             # Comprehensive offline regression & reload test suite
├── scripts/audit_release.js          # Release hygiene & non-leakage audit script
├── benchmarks/                       # Verified 100,000-turn R3 benchmark summaries
├── docs/
│   └── Kept_R1_ARVB_Technical_Paper.pdf  # Complete v3.1 empirical paper (33 pages)
├── LICENSE                           # PolyForm Noncommercial License 1.0.0 (Code)
└── LICENSE-DOCS                      # CC BY-NC 4.0 (Paper & Benchmarks)
```

---

## Citation

If you use **Kept R3** or the accompanying **ARVB** technical report in academic work, please cite:

```bibtex
@misc{zhang2026keptr3,
  title  = {Kept R3: Zero-Dependency Local Conversational Memory with Materialized Views and Post-Retrieval Context Budgeting},
  author = {Guangjin Zhang},
  year   = {2026},
  url    = {https://github.com/YanXue54/kept-r3}
}
```

## Commercial Licensing & Contact

For commercial authorization or collaboration inquiries, contact **Guangjin Zhang** (`yxue96753@gmail.com`).

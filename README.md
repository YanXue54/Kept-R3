# Kept R3

**Zero-Dependency Local Conversational Memory & Retrieval Engine**
*(2D Micro-Block SSD Paging · Streaming K-Way BM25 Compaction · Bilingual 11-Dim Cognitive Ranking · Quantized Session Vectors · R3 Materialized Views · ARVB Context Budgeting)*

[中文文档 (README_ZH.md)](./README_ZH.md) · [Technical Paper (PDF)](./docs/Kept_R1_ARVB_Technical_Paper.pdf) · [ARVB Repro (`kept-eval`)](https://github.com/YanXue54/kept-eval) · [100K-Turn Benchmarks](./benchmarks/scale100k_r3_pinnacle_summary.md)

> **Layered License Notice (Strictly Clarified):**
> - **Kept R1–R3 Engine (`src/` excluding `presentation.js`)**: **PolyForm Noncommercial License 1.0.0** ([LICENSE](./LICENSE)). Personal study, academic research, modification, and non-commercial redistribution are freely permitted; **commercial use, commercial SaaS hosting, or commercial product integration is strictly prohibited without prior written authorization**.
> - **ARVB Post-Retrieval Budgeting (`src/core/presentation.js`)**: **MIT License** ([LICENSE-ARVB-MIT](./LICENSE-ARVB-MIT)), matching the accompanying technical paper and [`YanXue54/kept-eval`](https://github.com/YanXue54/kept-eval).
> - **Paper PDF & Benchmark Archives (`docs/`, `benchmarks/`)**: **CC BY-NC 4.0** ([LICENSE-DOCS](./LICENSE-DOCS)).

---

## Why Kept R3?

Most LLM memory frameworks either require heavy external infrastructure (Docker, PostgreSQL, Qdrant/Milvus, local GPU embedding servers) or degrade when personal chat archives cross tens of thousands of turns:
- **Small-file storms & RAM blowup** when storing 100,000+ turns on consumer laptops;
- **Assistant verbosity eviction** under tight token caps (assistant replies run 5×–12× longer than short user facts);
- **Scattered cross-session entities & arithmetic drift** on counting, summation, and calendar day-delta queries.

**Kept R3** is a **100% pure Node.js (`>= 18`), zero-npm-dependency** local memory & retrieval stack designed to run 100,000+ conversational turns on an ordinary laptop without Docker, external databases, or mandatory GPU services.

*(Scope Note: Kept's next-generation commercial sensory/cognitive engine **Z1 / E7** and desktop application use a separate architecture and remain closed-source. This repository open-sources the complete, self-contained **Kept R1–R3** storage, indexing, retrieval, materialized-view, and ARVB budgeting stack.)*

---

## Architecture Overview

```text
User / Assistant Turns & Atomic Facts
        │
        ├──► 1. Storage & Demand-Paging (`src/core/block_store.js`, `shard_postings.js`, `atomic_fs.js`)
        │       • Monthly `.pack` byte-offset SSD paging + bounded read-only FD pool (zero small-file storms)
        │       • 256B–4KB adaptive Bloom filters + 1-bit Multi-Centroid Zone Maps
        │       • Streaming O(K)-RAM K-way merge BM25 compaction + physical tombstone reclamation
        │       • Bounded LRU RAM Governor + crash-safe atomic writes (Atomics.wait backoff, zero CPU spin)
        │
        ├──► 2. Bilingual 11-Dim Ranking & Quantized Session Vectors (`src/core/memory.js`, `tokenize.js`, `vector.js`)
        │       • Zero-dependency ZH + EN stemmer, char n-grams & relative-date parser
        │       • 4-Key Hyper-Scale Router (Hot Core → Entity Index → Zone Map → Key 2C Dense Session Channel)
        │       • Optional 1-bit SWAR + disk-paged Int8 `QuantizedSessionIndex` wired directly into `KeptR3`
        │
        ├──► 3. R3 Materialized Views (`src/core/materialized_views.js`)
        │       • EntityTimelineIndex: exact corpus df-gated, Jaccard-deduplicated cross-session timelines (¥0 write LLM)
        │       • DomainPreferenceLedger: 10 bilingual life domains with recency weighting
        │       • ProgramAidedVerifier: deterministic JS count / sum / calendar day-delta reconciliation
        │
        └──► 4. ARVB Post-Retrieval Context Budgeting (`src/core/presentation.js` — MIT)
                • 1.91 ms deterministic CPU transform (alpha=1.15, gamma=0.03, L=460)
                • Corpus-wide Paper Eq.(1) skew gate (n_user >= 8, n_asst >= 8, mu_asst >= 550, rho >= 2.0)
                • Automatic reverse-skew bypass for coding logs + pairwise calendar math scaffold
```

---

## 30-Second Quickstart & Local Scale Benchmark (Zero API Keys)

```bash
git clone https://github.com/YanXue54/Kept-R3.git
cd Kept-R3
node examples/quickstart.js   # 30-second end-to-end demo
npm test                      # Full offline regression suite
npm run bench                 # Reproducible 20,000-turn local scale benchmark
npm run bench:100k            # Full 100,000-turn local scale benchmark
npm run audit                 # Zero-leakage / zero-dependency release audit
```

### Minimal SDK Usage (Local Offline + Optional Embedder / Extractor)

```js
const { KeptR3, createOpenAiExtractor } = require('./src');

const mem = new KeptR3({
  dataDir: './my-memory',
  // Optional: enable Key 2C hybrid dense session search (1-bit SWAR + disk-paged Int8)
  // embeddingDim: 384,
  // embedder: async (texts) => myLocalOrRemoteEmbedder(texts),
  // Optional: enable write-path L2 atomic fact extraction with source_turn_ids provenance
  // extractor: createOpenAiExtractor({ baseUrl: 'https://api.openai.com/v1', apiKey: process.env.OPENAI_API_KEY, model: 'gpt-4o-mini' })
});

// 1. Append verbatim dialogue turns into monthly .pack micro-blocks + BM25 postings
mem.addTurns([
  { sessionId: 's1', date: '2026-01-14', role: 'user', text: 'I bought a Sony A7IV for $2499.', entities: ['Sony A7IV'] },
  { sessionId: 's2', date: '2026-03-02', role: 'user', text: 'Took my Sony A7IV to Kyoto.', entities: ['Sony A7IV', 'Kyoto'] }
], { flush: true });

// 2. High-throughput batch ingestion into R3 Materialized Views (dirty-key sort + single disk append)
mem.addFacts([
  { sessionId: 's1', date: '2026-01-14', fact: 'Bought Sony A7IV ($2499).', entities: ['Sony A7IV'] },
  { sessionId: 's2', date: '2026-03-02', fact: 'Photographed Kyoto with Sony A7IV.', entities: ['Sony A7IV'] },
  { sessionId: 's2', date: '2026-03-02', kind: 'preference', fact: 'Prefers pour-over dark roast coffee.' }
]);

// Or run full write-path ingestion (turns + optional embedding + provenance-verified fact extraction):
// await mem.ingestSession(sessionTurns, { sessionId: 's3', date: '2026-04-01' });

// 3. Retrieve + Deduplicated Entity Timelines + Corpus-Gated ARVB Budgeting + Calendar Math
const out = mem.retrieve('What is my history with Sony A7IV?', { budgetTokens: 3600 });
// Or with async query embedding: const out = await mem.retrieveAsync('...');
console.log(out.context);

// 4. Deterministic JS reconciliation for counting / summation / date-interval answers
const checked = mem.verifyAnswer(rawStructuredModelOutput);

// 5. Logical tombstone + streaming K-way compaction + clean FD shutdown
// mem.tombstone('old_turn_id');
// mem.compact();
mem.close();
```

### Threading Model (Embedded vs. Server)

`KeptR3` is a **synchronous embedded local storage engine** (similar to SQLite) optimized for single-user desktop/CLI apps and reproducible research harnesses. If you integrate `KeptR3` inside a multi-request Node.js HTTP/WebSocket server, use the bundled zero-dependency worker-thread wrapper so disk I/O never blocks the main event loop:

```js
const { KeptR3WorkerClient } = require('./src');

const mem = new KeptR3WorkerClient({ dataDir: './server-memory' });
await mem.addTurns([{ sessionId: 's1', date: '2026-04-01', role: 'user', text: 'Hello from worker thread.' }], { flush: true });
const res = await mem.retrieve('Hello', { budgetTokens: 1200 });
await mem.close();
```

---

## Empirical Results & Accompanying Technical Paper

### 1. ARVB Context Budgeting — Peer-Review-Grade Benchmarks (`docs/Kept_R1_ARVB_Technical_Paper.pdf`)

Full 33-page empirical study included in [`docs/Kept_R1_ARVB_Technical_Paper.pdf`](./docs/Kept_R1_ARVB_Technical_Paper.pdf) with full reproduction scripts and pre-registered manifests at **[`YanXue54/kept-eval`](https://github.com/YanXue54/kept-eval)**:
- **LongMemEval\_S dense retrieval pool (`n = 400`, 3,600-token cap)**: 3-run ARVB reaches **84.50% ± 1.25%**, outperforming raw truncation (`62.75%`), raw skip-to-fit (`67.75%`), and header-preserving GPU **LLMLingua-2** (`75.50%`, **+7.75 pt** single-run paired / **+9.00 pt** 3-run mean) at **251× lower stage latency** (`1.91 ms` pure CPU).
- **Unseen benchmark `PersonaMem-v2` (`n = 200`, Holm-adjusted across `m = 43` tests)**: Locked ARVB lifts 3-run `DeepSeek-Flash` from **41.17% → 48.83%** (**+7.67 pt**, `p_pool43 = 0.0225`).
- **Explicit negative-result boundaries**: Automatically bypasses **153 / 153** reverse-skew `CodeMemo` coding queries (preventing a `-10.68 pt` regression) and honestly documents wide-budget (`B >= 6,000`) and mid-tier reasoning reader bounds.

### 2. 100,000-Turn Local Archive Progression (`benchmarks/`, `n = 100`, `deepseek-flash`)

Full evaluation summaries archived in [`benchmarks/`](./benchmarks/). We explicitly separate the contributions of the **R2+ paged storage + L2 fact architecture** and the **R3 materialized views**:

| Configuration (100,000 Real Turns) | End-to-End Accuracy (95% CI) | Blanks | Ret-Hit (Any / All-Gold) | Avg Tokens | Cost (¥/100q) | Paired McNemar Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Flat Dense Baseline (~25% ref) / Flat BM25 (~51% ref) | — | — | — | — | — | R3 Wide-6500 vs Flat Dense: **+56 net** (`p < 1e-10`); vs Flat BM25: **+30 net** (`p = 1e-6`) |
| Kept R2+ Paged Storage + L2/L1 (`3,500` cap) | 80.00% `[71.12%, 86.66%]` | 4 | 95.8% / 86.3% | 3,465 | ¥0.94 | Primary leap (Flat → 80%) comes from the R2+ paged storage + L2 architecture |
| **Kept R3 Wide-6500** *(+ Materialized Views)* | **81.00%** `[72.22%, 87.49%]` | **0** | **97.89% / 93.68%** | 5,865 | ¥1.48 | **+7.4 pt All-Gold Ret-Hit** & blanks `4 → 0`; vs R2+ `80% → 81%` (`p = 1.0`, bounded by reader synthesis at `n=100`) |
| Kept R3 Free-Form *(tighter budget)* | 78.00% `[68.93%, 85.00%]` | 0 | 97.89% / 92.63% | 3,652 | ¥1.07 | +53 net vs Flat Dense (`p < 1e-10`) |
| Kept R3 + Full-Session Map-Reduce *(negative control)* | 75.00% `[65.70%, 82.45%]` | 0 | 97.89% / 93.68% | 3,972 | ¥2.01 | `p = 0.0771` vs Wide-6500 (over-filtering regression honestly reported) |

*Note: External 100k LLM-judged logs are archived in `benchmarks/`; to verify local storage throughput, `.pack` footprint, bounded fence RAM, compaction, and millisecond query latency yourself in 30 seconds with zero API keys, run `npm run bench` or `npm run bench:100k`.*

---

## Repository Layout

| Path | License | Description |
| :--- | :---: | :--- |
| [`src/index.js`](./src/index.js) & [`src/index.d.ts`](./src/index.d.ts) | PolyForm NC 1.0 | Unified `KeptR3` SDK, `createOpenAiExtractor`, strict TypeScript definitions |
| [`src/worker_client.js`](./src/worker_client.js) | PolyForm NC 1.0 | Zero-dependency `worker_threads` async client for server apps |
| [`src/core/block_store.js`](./src/core/block_store.js) | PolyForm NC 1.0 | Monthly `.pack` SSD paging, Zone Maps, corpus `roleStats`, bounded FD pool |
| [`src/core/shard_postings.js`](./src/core/shard_postings.js) | PolyForm NC 1.0 | Disk-paged BM25 postings, O(K) streaming K-way compaction, tombstone reclamation |
| [`src/core/materialized_views.js`](./src/core/materialized_views.js) | PolyForm NC 1.0 | Deduplicated `EntityTimelineIndex`, `DomainPreferenceLedger`, `ProgramAidedVerifier` |
| [`src/core/presentation.js`](./src/core/presentation.js) | **MIT** | ARVB budgeting (Paper Eq. 1 gating) & pairwise calendar math |
| [`src/core/memory.js`](./src/core/memory.js), [`tokenize.js`](./src/core/tokenize.js), [`vector.js`](./src/core/vector.js), [`atomic_fs.js`](./src/core/atomic_fs.js) | PolyForm NC 1.0 | 11-dim ranker, bilingual tokenizer, `QuantizedSessionIndex`, atomic I/O |
| [`src/core/vault.js`](./src/core/vault.js), [`evolution.js`](./src/core/evolution.js) | PolyForm NC 1.0 | Standalone lightweight JSONL vault & optional affective/policy helpers |
| [`docs/Kept_R1_ARVB_Technical_Paper.pdf`](./docs/Kept_R1_ARVB_Technical_Paper.pdf) | CC BY-NC 4.0 | Accompanying 33-page technical paper (v3.1) |
| [`scripts/bench_scale.js`](./scripts/bench_scale.js), [`test/test_r3_stack.js`](./test/test_r3_stack.js) | PolyForm NC 1.0 | Reproducible 20k/100k local scale benchmark & offline regression test matrix |

---

## Citation & Commercial Licensing

```bibtex
@misc{zhang2026keptr3,
  title  = {Kept R3: Zero-Dependency Local Conversational Memory, Materialized Views, and Role-Asymmetric Context Budgeting},
  author = {Guangjin Zhang},
  year   = {2026},
  url    = {https://github.com/YanXue54/Kept-R3}
}
```

For commercial licensing inquiries regarding the Kept R1–R3 storage/retrieval engine, contact **Guangjin Zhang** (`yxue96753@gmail.com`).

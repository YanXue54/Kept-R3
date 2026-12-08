# Kept R3 · Full Materialized Silicon Brain (4 Pillars, deepseek-flash) @ 100,000 Real Turns (n = 100)

- **Estimated Flash-Only Spend**: ¥1.49 RMB ($0.205 USD, ¥0 ingestion/embed cost)
- **Pillar Activations**: Entity Timelines injected on **70/100** Qs | Narrow Gap Point-Shot triggered on **12/100** Qs (+2 facts / +5 turns) | Program-Aided Verification on **49/100** Qs (JS reconciled: 2)

## 1. End-to-End Progression @ 100,000 Real Turns (Exact Same `deepseek-flash` Reader)

| Arm | Accuracy (95% CI) | Abstention | Ret-Hit (All-Gold) | Ctx-Hit (All-Gold) | Avg Tok | Cost (¥/100q) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `kept_r2_plus_l2_full` (R2+ Prev) | 80.00% (80/100) [71.12%, 86.66%] | 5/5 | 95.8%* (86.3%*) | 95.8%* (86.3%*) | 3465 | ¥0.94 |
| `kept_r3_flash` (**Kept R3 · 4 Pillars**) | **78.00%** (78/100) [68.93%, 85.00%] | 5/5 | 97.89% (92.63%) | 96.84% (85.26%) | 3651.81 | ¥1.408 |

## 2. Per-Category Breakdown

| Category (n) | R2+ Full L2+L1 (80%) | **Kept R3 (`deepseek-flash`)** |
| :--- | :---: | :---: |
| `knowledge-update` (17) | 88.2% | **88.2%** (15/17) |
| `multi-session` (24) | 62.5% | **50.0%** (12/24) |
| `single-session-assistant` (12) | 100.0% | **100.0%** (12/12) |
| `single-session-preference` (6) | 50.0% | **33.3%** (2/6) |
| `single-session-user` (16) | 93.8% | **93.8%** (15/16) |
| `temporal-reasoning` (25) | 80.0% | **88.0%** (22/25) |

## 3. Paired McNemar Tests

- **r3_flash_vs_r2_full_80**: rescued=3, regressed=5, net=-2, χ²=0.125, **p = 0.723674**
- **r3_flash_vs_wide_raw72**: rescued=12, regressed=6, net=+6, χ²=1.3889, **p = 0.238593**
- **r3_flash_vs_r2_free60**: rescued=22, regressed=4, net=+18, χ²=11.1154, **p = 0.000856**
- **r3_flash_vs_flat_bm25**: rescued=29, regressed=2, net=+27, χ²=21.8065, **p = 0.000003**
- **r3_flash_vs_flat_dense**: rescued=56, regressed=3, net=+53, χ²=45.8305, **p = 0**

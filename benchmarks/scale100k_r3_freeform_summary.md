# Kept R3 Free-Form Reasoning (`deepseek-flash`) @ 100,000 Real Turns (n = 100)

- **Incremental Spend**: ¥0.62 RMB | **Full 100q System Cost**: ¥1.07 | **Blank Answers**: 1/100

## 1. End-to-End Progression @ 100,000 Real Turns (Same `deepseek-flash` Reader)

| Arm | Accuracy (95% CI) | Abstention | Ret-Hit (All-Gold) | Ctx-Hit (All-Gold) | Avg Tok | Cost (¥/100q) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `kept_r2_plus_l2_full` (R2+ Prev) | 80.00% (80/100) [71.12%, 86.66%] | 5/5 | 95.8%* (86.3%*) | 95.8%* (86.3%*) | 3465 | ¥0.94 |
| `kept_r3_json` (Forced JSON + JS Sum) | 78.00% (78/100) [68.93%, 85.00%] | 5/5 | 97.89% (92.63%) | 96.84% (85.26%) | 3652 | ¥1.41 |
| `kept_r3_freeform` (**Kept R3 Free-Form**) | **78.00%** (78/100) [68.93%, 85.00%] | 5/5 | 97.89% (92.63%) | 96.84% (85.26%) | 3651.81 | ¥1.07 |

## 2. Per-Category Breakdown

| Category (n) | R2+ Full (80%) | R3 Forced JSON (78%) | **Kept R3 Free-Form** |
| :--- | :---: | :---: | :---: |
| `knowledge-update` (17) | 88.2% | 88.2% | **88.2%** (15/17) |
| `multi-session` (24) | 62.5% | 50.0% | **58.3%** (14/24) |
| `single-session-assistant` (12) | 100.0% | 100.0% | **100.0%** (12/12) |
| `single-session-preference` (6) | 50.0% | 33.3% | **33.3%** (2/6) |
| `single-session-user` (16) | 93.8% | 93.8% | **93.8%** (15/16) |
| `temporal-reasoning` (25) | 80.0% | 88.0% | **80.0%** (20/25) |

## 3. Paired McNemar Tests

- **r3_freeform_vs_r3_json**: rescued=2, regressed=2, net=+0, χ²=0, **p = 1**
- **r3_freeform_vs_r2_full_80**: rescued=2, regressed=4, net=-2, χ²=0.1667, **p = 0.683091**
- **r3_freeform_vs_wide_raw72**: rescued=12, regressed=6, net=+6, χ²=1.3889, **p = 0.238593**
- **r3_freeform_vs_r2_free60**: rescued=21, regressed=3, net=+18, χ²=12.0417, **p = 0.00052**
- **r3_freeform_vs_flat_bm25**: rescued=29, regressed=2, net=+27, χ²=21.8065, **p = 0.000003**
- **r3_freeform_vs_flat_dense**: rescued=56, regressed=3, net=+53, χ²=45.8305, **p = 0**

# Kept R3 Pinnacle · Wide-6500 + Full-Session Map-Reduce (`deepseek-flash`) @ 100,000 Real Turns

- **Total Benchmark Spend**: ¥2.91 RMB ($0.401 USD, Map-Reduce MAP=¥0.759)
- **Full-Session Map-Reduce**: triggered on **49/100** Qs (read avg **7.84** full sessions -> filtered to **2.33** verified relevant sessions!)

## 1. End-to-End Progression @ 100,000 Real Turns

| Arm | Accuracy (95% CI) | Blanks | Ret-Hit (All-Gold) | Ctx-Hit (All-Gold) | Avg Tok | Cost (¥/100q) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `kept_r2_plus_l2_full` (R2+ 3500) | 80.00% (80/100) [71.12%, 86.66%] | 4 | 95.8%* (86.3%*) | 95.8%* (86.3%*) | 3465 | ¥0.94 |
| `kept_r3_wide_6500` (**R3 Wide-6500**) | **81.00%** (81/100) [72.22%, 87.49%] | 0 | 97.89% (93.68%) | 96.84% (85.26%) | 5864.67 | ¥1.483 |
| `kept_r3_plus_session_mr` (**R3+ Session MR**) | **75.00%** (75/100) [65.70%, 82.45%] | 0 | 97.89% (93.68%) | full-session | 3972.41 | ¥2.011 |

## 2. Per-Category Breakdown

| Category (n) | R2+ Full 3500 (80%) | **Kept R3 Wide-6500** | **Kept R3+ Session MR** |
| :--- | :---: | :---: | :---: |
| `knowledge-update` (17) | 88.2% | **88.2%** (15/17) | **88.2%** (15/17) |
| `multi-session` (24) | 62.5% | **66.7%** (16/24) | **54.2%** (13/24) |
| `single-session-assistant` (12) | 100.0% | **100.0%** (12/12) | **100.0%** (12/12) |
| `single-session-preference` (6) | 50.0% | **50.0%** (3/6) | **50.0%** (3/6) |
| `single-session-user` (16) | 93.8% | **93.8%** (15/16) | **93.8%** (15/16) |
| `temporal-reasoning` (25) | 80.0% | **80.0%** (20/25) | **68.0%** (17/25) |

## 3. Paired McNemar Tests

- **r3_wide6500_vs_r2_80**: rescued=3, regressed=2, net=+1, χ²=0, **p = 1**
- **r3_session_mr_vs_r2_80**: rescued=3, regressed=8, net=-5, χ²=1.4545, **p = 0.2278**
- **r3_session_mr_vs_wide6500**: rescued=1, regressed=7, net=-6, χ²=3.125, **p = 0.0771**
- **r3_best_vs_wide_raw72**: rescued=14, regressed=5, net=+9, χ²=3.3684, **p = 0.066457**
- **r3_best_vs_r2_free60**: rescued=25, regressed=4, net=+21, χ²=13.7931, **p = 0.000204**
- **r3_best_vs_flat_bm25**: rescued=32, regressed=2, net=+30, χ²=24.7353, **p = 0.000001**
- **r3_best_vs_flat_dense**: rescued=58, regressed=2, net=+56, χ²=50.4167, **p = 0**

# K1-v2 (Pivot v2) Results (FULL GPU) — Verdict: **NO-GO**

| Model | R² State (↑ >0.90) | R² Noisy-TV (↓ <0.05) | Optimal Step Rate | Gamble-Trap Rate (↓ <5%) | Closed-Loop Goal Rate |
|---|---:|---:|---:|---:|---:|
| `MSE_LeJEPA_HIQL` | 0.9325 ± 0.0187 | -0.0004 ± 0.0002 | 74.5% | 7.2% | 44.2% |
| `CG_JEPA_FSQ_IDM` | 0.6444 ± 0.0381 | 0.0879 ± 0.0261 | 53.3% | 15.7% | 43.5% |
| `Hindsight_O8_OrbitProbe` | 0.1381 ± 0.0453 | 0.0904 ± 0.0028 | 0.0% | 100.0% | 0.0% |
| `HOLON_v1_UnimodalCIOB` | 0.9178 ± 0.0754 | -0.0007 ± 0.0001 | 64.8% | 6.7% | 42.3% |
| `HOLON_JEPA_v2` | 0.9770 ± 0.0065 | -0.0010 ± 0.0001 | 84.8% | 1.2% | 60.3% |

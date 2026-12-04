# K1-v2 (Pivot v2) Results (FULL GPU) — Verdict: **NO-GO**

| Model | R² State (↑ >0.90) | R² Noisy-TV (↓ <0.05) | Optimal Step Rate | Gamble-Trap Rate (↓ <5%) | Closed-Loop Goal Rate |
|---|---:|---:|---:|---:|---:|
| `MSE_LeJEPA_HIQL` | 0.9325 ± 0.0187 | -0.0004 ± 0.0002 | 74.8% | 17.2% | 86.2% |
| `CG_JEPA_FSQ_IDM` | 0.6796 ± 0.0733 | 0.0758 ± 0.0205 | 40.0% | 31.5% | 17.7% |
| `Hindsight_O8_OrbitProbe` | 0.1198 ± 0.0088 | 0.0848 ± 0.0060 | 0.0% | 100.0% | 0.0% |
| `HOLON_v1_UnimodalCIOB` | 0.7925 ± 0.1956 | -0.0003 ± 0.0005 | 44.8% | 1.8% | 67.0% |
| `HOLON_JEPA_v2` | 0.9824 ± 0.0041 | -0.0009 ± 0.0002 | 86.0% | 7.3% | 93.5% |

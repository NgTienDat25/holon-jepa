# K1-v2 (Pivot v1) Results (FULL GPU) — Verdict: **NO-GO**

| Model | R² State (↑ >0.90) | R² Noisy-TV (↓ <0.05) | Optimal Step Rate | Gamble-Trap Rate (↓ <5%) | Closed-Loop Goal Rate |
|---|---:|---:|---:|---:|---:|
| `MSE_LeJEPA_HIQL` | 0.8867 ± 0.0217 | -0.0006 ± 0.0003 | 7.5% | 88.5% | 95.8% |
| `CG_JEPA_FSQ_IDM` | 0.1804 ± 0.2566 | 0.1477 ± 0.0174 | 13.2% | 56.3% | 77.3% |
| `Hindsight_O8_OrbitProbe` | 0.0332 ± 0.0243 | 0.1074 ± 0.0148 | 0.0% | 100.0% | 0.0% |
| `HOLON_v1_UnimodalCIOB` | 0.3870 ± 0.0719 | 0.0010 ± 0.0012 | 33.7% | 16.7% | 60.0% |
| `HOLON_JEPA_v2` | 0.6325 ± 0.0258 | -0.0008 ± 0.0003 | 27.0% | 6.3% | 52.2% |

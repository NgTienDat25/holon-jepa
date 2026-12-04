# K1-v2 Results (FULL GPU) — Verdict: **NO-GO**

| Model | R² State (↑ >0.90) | R² Noisy-TV (↓ <0.05) | Optimal Step Rate | Gamble-Trap Rate (↓ <5%) | Closed-Loop Goal Rate |
|---|---:|---:|---:|---:|---:|
| `MSE_LeJEPA_HIQL` | -0.0020 ± 0.0004 | -0.0014 ± 0.0004 | 15.3% | 3.3% | 55.5% |
| `CG_JEPA_FSQ_IDM` | -0.0011 ± 0.0003 | 0.0580 ± 0.0200 | 50.3% | 9.2% | 52.7% |
| `Hindsight_O8_OrbitProbe` | -0.0014 ± 0.0003 | -0.0017 ± 0.0003 | 0.0% | 100.0% | 0.0% |
| `HOLON_v1_UnimodalCIOB` | -0.0015 ± 0.0009 | -0.0018 ± 0.0005 | 11.8% | 1.5% | 34.7% |
| `HOLON_JEPA_v2` | -0.0019 ± 0.0006 | -0.0016 ± 0.0003 | 25.2% | 19.0% | 79.8% |

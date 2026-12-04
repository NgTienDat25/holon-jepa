# K1-v2 (Pivot v2) Results (FULL GPU) — Verdict: **GO**

| Model | R² State (↑ >0.90) | R² Noisy-TV (↓ <0.05) | Optimal Step Rate | Gamble-Trap Rate (↓ <5%) | Closed-Loop Goal Rate |
|---|---:|---:|---:|---:|---:|
| `MSE_LeJEPA_HIQL` | 0.9325 ± 0.0187 | -0.0004 ± 0.0002 | 75.3% | 16.8% | 85.7% |
| `CG_JEPA_FSQ_IDM` | 0.6369 ± 0.0341 | 0.0825 ± 0.0125 | 46.3% | 11.7% | 27.5% |
| `Hindsight_O8_OrbitProbe` | 0.1143 ± 0.0100 | 0.0803 ± 0.0082 | 0.0% | 100.0% | 0.0% |
| `HOLON_v1_UnimodalCIOB` | 0.7929 ± 0.1960 | -0.0003 ± 0.0005 | 44.2% | 1.8% | 63.8% |
| `HOLON_JEPA_v2` | 0.9824 ± 0.0041 | -0.0009 ± 0.0002 | 100.0% | 0.0% | 100.0% |

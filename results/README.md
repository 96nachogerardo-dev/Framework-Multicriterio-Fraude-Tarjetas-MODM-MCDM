# Results

Empty on purpose: **the experiments have not been run yet**.

When the protocol is executed, each dataset gets a folder (`results/ieee_cis/`, `results/ulb/`) with:

| File | Produced by | Content |
|---|---|---|
| `split_report.json` | `01_prepare_data.py` | checksums, duplicates removed, rows and frauds per partition |
| `generation.csv` | `02_generate.py` | 168 configurations × validation metrics and latency |
| `front.csv`, `front_repeated.csv` | `03_select.py` | Pareto front; 5-seed metrics and SHAP stability |
| `selection.json` | `03_select.py` | AHP weights and CR, TOPSIS ranking, sensitivity, optimal and robust configurations |
| `test_report.json` | `04_test.py` | single test evaluation, per-window recall@1 %, Wilcoxon-Holm, Friedman, bootstrap intervals |

`selection.json` must be committed **before** running `04_test.py`, so that the test set is used only once.

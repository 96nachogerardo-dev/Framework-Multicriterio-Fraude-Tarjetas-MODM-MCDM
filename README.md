# Capacity-Aware Multi-Criteria Selection of Machine Learning Configurations for Card-Not-Present Fraud Detection

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![Code License](https://img.shields.io/badge/Code-MIT-green)](LICENSE)
[![Docs License](https://img.shields.io/badge/Docs-CC%20BY%204.0-lightgrey)](#license)
[![Status](https://img.shields.io/badge/Status-Protocol%20defined%20%C2%B7%20experiments%20pending-orange)](#status)

🇪🇸 [Versión en español](README.es.md)

Code, protocol and documents of the master's thesis project

> G. J. Ignacio Villacorta, **"Framework multicriterio para detectar fraude en compras no presenciales con tarjeta mediante aprendizaje automático bajo capacidad limitada de alertas"**, Master's in Artificial Intelligence, Universidad Nacional Mayor de San Marcos (UNMSM), Lima, Peru, 2026.

and of the associated manuscript *"Capacity-Aware Multi-Criteria Selection of Machine Learning Configurations for Card-Not-Present Fraud Detection: A Systematic Review and Evaluation Protocol"* ([PDF](docs/paper/IGNACIO_GERARDO_Paper_Ingles_v1.pdf)).

---

## Table of Contents

- [Status](#status)
- [Overview](#overview)
- [Systematic review: the gap](#systematic-review-the-gap)
- [Framework](#framework)
- [Evaluation protocol](#evaluation-protocol)
- [Repository structure](#repository-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Documents](#documents)
- [Ethics and data governance](#ethics-and-data-governance)
- [License](#license)
- [Citation](#citation)

---

## Status

| Component | State |
|---|---|
| Problem, objectives and hypotheses (thesis Ch. I) | ✅ Done |
| Theoretical framework and PRISMA 2020 review, 23 studies (Ch. II) | ✅ Done |
| Methodology and pre-specified protocol (Ch. III) | ✅ Done |
| Framework code (data, 168 configurations, MODM, MCDM, statistics) | ✅ Implemented and tested on synthetic data |
| Experiments on IEEE-CIS and ULB | ⏳ **Pending — no results are reported yet** |

> ⚠️ **No thesis results are reported in this repository yet.** The numbers printed by `examples/demo_synthetic.py` come from simulated data and only show that the pipeline runs end to end.

---

## Overview

Fraud prevention teams can review only a small share of the alerts their models raise, yet models are usually evaluated with global metrics and selected by a single metric. This project proposes a **capacity-aware, multi-criteria framework** to choose the model configuration to deploy:

- the decision alternative is the **configuration** (algorithm × imbalance treatment × hyperparameters), not the algorithm;
- detection is measured as **recall@k** with a review capacity of **k = 1 %** of transactions (0.5 %, 2 % and 5 % as sensitivity);
- a **MODM** stage keeps the Pareto front, and an **MCDM** stage (AHP-TOPSIS) ranks it, adding the **stability of SHAP explanations**;
- a weight-sensitivity analysis distinguishes the **optimal** configuration from the **robust** one.

## Systematic review: the gap

A PRISMA 2020 review (Scopus, IEEE Xplore and OpenAlex, 2019–2026; search on 12 Dec 2026) screened **205 records** and included **23 studies**.

| Concept | Yes | Partial | No |
|---|---:|---:|---:|
| Limited review capacity | 6 | 3 | 14 |
| Multiple criteria to select | 2 | 5 | 16 |
| Temporal split | 17 | 0 | 6 |

None of the 23 studies both fixes a limited review capacity **and** selects the model with a formal multi-criteria method, and none uses AHP or TOPSIS. A multi-criteria ranking for card fraud already exists (Yüzügüldü et al., 2026, abstract only), so the contribution is the **combination**, not the first multi-criteria framework in the domain.

<p align="center"><img src="docs/figures/fig_prisma_en.png" width="420" alt="PRISMA flow diagram"></p>

## Framework

<p align="center"><img src="docs/figures/fig_framework_en.png" width="420" alt="Framework stages"></p>

| Factor | Levels | No. |
|---|---|---:|
| Algorithm | Logistic regression (baseline); Random Forest, XGBoost, LightGBM; MLP, TabNet, FT-Transformer | 7 |
| Imbalance treatment | Unweighted; class weighting in the loss (no synthetic oversampling) | 2 |
| Hyperparameters | 12 settings per algorithm ([`configs/search_space.yaml`](configs/search_space.yaml)) | 12 |
| **Total** | 7 × 2 × 12 per dataset | **168** |

| Stage | What it does | Code |
|---|---|---|
| 1. Generate | Train the 168 configurations (seed 11), measure on validation | `scripts/02_generate.py` |
| 2. Filter (MODM) | Drop p95 latency > 100 ms; Pareto front on recall@1 %, FPR@R50, latency | `fraud_mcdm/modm.py` |
| 3. Rank (MCDM) | Retrain the front with 5 seeds; SHAP stability; AHP weights (CR < 0.10); TOPSIS | `fraud_mcdm/mcdm.py` |
| 4. Check | 2,000 weight vectors (± 20 %), equal weights, leave-one-out → robust configuration | `fraud_mcdm/mcdm.py` |
| 5. Test once | Frozen configurations vs. logistic regression and the max-AUC-PR configuration | `scripts/04_test.py` |

## Evaluation protocol

| Item | Decision |
|---|---|
| Datasets | **IEEE-CIS** (590,540 transactions, 3.5 % fraud) decides the hypotheses; **ULB** (284,807, 0.17 %) is a contrast |
| Split | Chronological 60/20/20; preprocessing fitted on training only; exact duplicates removed first; test used **once** |
| Metrics | recall@k (main), precision@k, AUC-PR, FPR@R50, p95 latency, SHAP stability (Jaccard of top-10 features) |
| Statistics | 10 consecutive temporal windows of the IEEE-CIS test set; paired Wilcoxon with Holm; Friedman + Kendall's W; block bootstrap (2,000) in ULB |
| Seeds | 11, 22, 33, 44, 55 |

**Hypotheses.** HG: at least one selected configuration beats logistic regression in recall@1 % without a higher FPR@R50. HE1: XGBoost and LightGBM beat logistic regression. HE2: deep learning beats logistic regression but not the tree-based models. HE3: family differences are significant and keep their order in both datasets. HE4: the selected configuration differs from the max-AUC-PR one.

| ID | Threshold (fixed before experimentation) |
|---|---|
| U1 | recall@1 % ≥ 70 % of the attainable maximum (0.20 IEEE-CIS; 0.70 ULB) |
| U2 | Difference from baseline ≥ 0.05 of the maximum, p < 0.05 |
| U3 | FPR@R50 not higher than logistic regression |
| U4–U5 | Friedman p < 0.05; same family order in both datasets |
| U6 | Selected ≠ max-AUC-PR configuration |
| U7–U8 | AHP CR < 0.10; robust configuration first in ≥ 80 % of weight scenarios |
| U9–U10 | p95 latency ≤ 100 ms; SHAP stability ≥ 0.60 |

The AHP judgments in [`configs/ahp_judgments.yaml`](configs/ahp_judgments.yaml) are currently an **author assumption**; the thesis plans to replace them with the judgments of at least three fraud prevention specialists (geometric mean).

## Repository structure

```
├── configs/
│   ├── search_space.yaml        # 7 algorithms × 2 treatments × 12 settings, evaluation and selection settings
│   └── ahp_judgments.yaml       # AHP pairwise judgments (author assumption for now)
├── src/fraud_mcdm/
│   ├── data.py                  # loading, duplicates, chronological split, leakage-safe preprocessing
│   ├── config_space.py          # generation of the 168 configurations (reproducible)
│   ├── models.py                # LR, RF, XGBoost, LightGBM, MLP, TabNet, FT-Transformer
│   ├── metrics.py               # recall@k, precision@k, FPR@R50, AUC-PR, latency, SHAP stability
│   ├── modm.py                  # latency filter and Pareto front
│   ├── mcdm.py                  # AHP, TOPSIS, weight sensitivity
│   ├── stats.py                 # temporal windows, Wilcoxon-Holm, Friedman, block bootstrap
│   └── pipeline.py              # the four stages
├── scripts/                     # 01_prepare_data → 02_generate → 03_select → 04_test
├── examples/demo_synthetic.py   # end-to-end smoke test on simulated data (not thesis results)
├── tests/                       # unit tests (pytest)
├── data/                        # raw data is NOT redistributed; see data/README.md
├── results/                     # filled when the experiments are run
└── docs/                        # thesis, labs, manuscripts (EN/ES) and figures
```

## Installation

```bash
git clone https://github.com/96nachogerardo-dev/Framework-Multicriterio-Fraude-Tarjetas-MODM-MCDM.git
cd Framework-Multicriterio-Fraude-Tarjetas-MODM-MCDM
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q                         # 15 unit tests
```

Planned hardware: a CPU-only virtual server (16 vCPUs, 62 GiB). Tree models and the selection stage run on CPU; deep learning models may be trained on a cloud GPU with the same splits and seeds, while latency is always measured on the same server, one transaction at a time.

## Usage

1. Download the datasets into `data/raw/` (see [`data/README.md`](data/README.md)).
2. Run the protocol for each dataset:

```bash
python scripts/01_prepare_data.py --dataset ieee_cis
python scripts/02_generate.py   --dataset ieee_cis --pilot 0.1   # pilot run (timing, bugs)
python scripts/02_generate.py   --dataset ieee_cis               # 168 configurations
python scripts/03_select.py     --dataset ieee_cis               # Pareto + AHP-TOPSIS + sensitivity
python scripts/04_test.py       --dataset ieee_cis               # run ONCE, after committing selection.json
```

Synthetic smoke test (about one minute on a laptop):

```bash
python examples/demo_synthetic.py
```

## Documents

| Document | File |
|---|---|
| Thesis draft, Chapters I–III (Spanish) | [docs/tesis/Avance_tesis_v6.pdf](docs/tesis/Avance_tesis_v6.pdf) |
| Course labs 2, 3, 4, 6 and 11 (Spanish) | [docs/laboratorios/IGNACIO_GERARDO_Laboratorios_2_3_4_6_11_v1.pdf](docs/laboratorios/IGNACIO_GERARDO_Laboratorios_2_3_4_6_11_v1.pdf) |
| Manuscript (English) | [docs/paper/IGNACIO_GERARDO_Paper_Ingles_v1.pdf](docs/paper/IGNACIO_GERARDO_Paper_Ingles_v1.pdf) |
| Manuscript (Spanish) | [docs/paper/IGNACIO_GERARDO_Paper_Español_v1.pdf](docs/paper/IGNACIO_GERARDO_Paper_Español_v1.pdf) |

## Ethics and data governance

Both datasets are public and anonymized and are **not redistributed** here; users must download them from Kaggle under their terms. No attempt is made to identify individuals, and no internal data from any financial institution is used. Results will not estimate fraud prevented in a Peruvian bank: what transfers is the procedure, which each institution should repeat with its own data, capacity and weights.

**Use of generative AI.** An AI assistant (Claude, by Anthropic) supported the literature search and screening, the writing and translation of the documents, and the coding of this repository. The author reviewed the content and is responsible for it.

## License

- Code: [MIT](LICENSE).
- Documents in `docs/`: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Datasets: governed by their original licenses on Kaggle (not included).

## Citation

```bibtex
@mastersthesis{ignacio2026fraudmcdm,
  author = {Ignacio Villacorta, Gerardo Jes{\'u}s},
  title  = {Framework multicriterio para detectar fraude en compras no presenciales con tarjeta mediante aprendizaje autom{\'a}tico bajo capacidad limitada de alertas},
  school = {Universidad Nacional Mayor de San Marcos},
  year   = {2026},
  type   = {Master's thesis project},
  note   = {Chapters I--III; experiments pending}
}
```

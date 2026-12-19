# Data

The datasets are public but are **not redistributed** in this repository. Download them from Kaggle
(an account is required and you must accept each dataset's terms) and place them as follows:

```
data/raw/
├── ieee-fraud-detection/
│   ├── train_transaction.csv
│   └── train_identity.csv
└── creditcard.csv
```

| Dataset | Source | Role |
|---|---|---|
| IEEE-CIS Fraud Detection (IEEE Computational Intelligence Society and Vesta Corporation, 2019) | https://www.kaggle.com/c/ieee-fraud-detection | Main dataset; decides the hypotheses |
| Credit Card Fraud Detection (Machine Learning Group – ULB) | https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud | Contrast dataset |

`scripts/01_prepare_data.py` records the SHA-256 checksum of every raw file in
`results/<dataset>/split_report.json`, removes exact duplicates before splitting and saves the
chronological 60/20/20 split to `data/processed/` (also ignored by git).

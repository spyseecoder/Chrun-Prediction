# Data Directory

This directory manages dataset artifacts across pipeline stages.

## Subdirectories

- `raw/` — Immutable original input dataset (`WA_Fn-UseC_-Telco-Customer-Churn.csv`, `7,043` rows × `21` columns, SHA-256 `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`). Included in the repository unmodified under upstream attribution.
- `interim/` — Intermediate artifacts produced during cleaning/validation (excluded from Git).
- `processed/` — Train/test split CSV outputs (`X_train.csv`, `X_test.csv`, `y_train.csv`, `y_test.csv`, ID files) generated locally by `notebooks/03_data_preprocessing.ipynb` (excluded from Git to avoid duplicating `data/raw/`).

## Attribution & Licensing

- **Upstream Owner & Repository:** IBM — [IBM/telco-customer-churn-on-icp4d](https://github.com/IBM/telco-customer-churn-on-icp4d) (`data/Telco-Customer-Churn.csv`)
- **Upstream Repository License:** Apache License, Version 2.0 (applied at the upstream repository level; no separate dataset-specific license is documented in the upstream repository). See [NOTICE](../NOTICE).
- The project software license ([LICENSE](../LICENSE), MIT) applies to project code and original documentation only and does not claim ownership over IBM's dataset.

## Guidelines

- Never modify `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv` in place.
- Never hardcode schema assumptions; configure column definitions in `config/config.yaml`.

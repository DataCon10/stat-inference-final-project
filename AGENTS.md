# AGENTS.md — Statistical Inference Final Project (UK 2016 EU Referendum)

> **Single source of truth for all AI coding agents** (Antigravity, Claude Code, Codex, Cursor, Windsurf, Copilot) across our 3-person team. Read this file before editing code, running analyses, or adding files.

---

## 1. Project Goal & Deliverables
- **Topic:** District-level statistical analysis of the 2016 UK EU Referendum (Brexit) Leave vote share across Great Britain Local Authority Districts (LADs), extending Becker, Fetzer & Novy (2017).
- **Deadline:** **December 20, 2026** (3-person team).
- **Deliverable:** Research paper, **maximum 15 pages** (excluding references & appendices); clean reproducible code submitted separately.
- **Required Course Components:**
  - **Part 1 (Sections 1–5 — Regression):** Penalized likelihood (Ridge, LASSO, BIC/EBIC), Bayesian regression / BMA ($MC^3$ with Zellner $g$-prior), and GAMs.
  - **Part 2 (Sections 6–7 — Multilevel / Latent Variables):** Hierarchical/multilevel models across UK macro-regions (random intercepts, random slopes, Level-2 regional predictors) and/or latent variable methods (factor models, clustering / GMM, or mixture of regressions).

---

## 2. Canonical Data Files (Always Use These)
All raw and teammate-specific files (`data/raw/`, `data/raw_SH/`, `data/preprocessed_SH/`, `data/merged_SH/`) are **read-only**. Do **not** modify raw files or load legacy files (`brexitevote-ep2017.dta`, `master_brexit_gb_380.csv`, `master_brexit_england_326.csv`, `merged_la_data.csv`) in new or updated modeling notebooks.

Build pipeline: `uv run python src/build_master_datasets.py`

| File | Shape | NaNs / Rank | Use For |
| :--- | :---: | :---: | :--- |
| `data/processed/master_gb_complete.csv` | `378 × 86` (`70` features) | `0` NaNs, full rank (`71/71`) | **Main Tier 1 (Full GB)** models across 11 regions (excludes tiny outliers City of London & Isles of Scilly) |
| `data/processed/master_england_complete.csv` | `324 × 123` (`107` features) | `0` NaNs, full rank (`108/108`) | **Tier 1 + Tier 2 (England)** deep-dive across 9 regions (adds DfE schools/HE, ethnicity, national identity, passports incl. Dual-EU, 7 IMD 2015 domains, 8 headline crime rates, marriage & religion) |
| `data/processed/master_regions_level2.csv` | `11 × 27` | `0` NaNs | **Part 2 Level-2** macro-region predictors (2015 GE shares, turnout diff, relative prices, exports/capita, EU exporters %, per-capita regional budgets) |
| `data/processed/master_subsamples_extra.csv` | `380 × 18` | Partial | Optional robustness/subsample checks only (`BREXITINDEXNARROW`, smoking, tourism, drug misuse, NHS waits) — **never** merge into main complete matrices |
| `data/processed/codebook_master.csv` | `148` vars | — | Authoritative provenance, Tier classification, and summary stats |

### Strict Data Rules
1. **Primary Join Key:** 2016 ONS LAD code (`Area_Code`). Region key for Part 2: `Region_Code` / `Region` ($J = 11$ GB macro-regions).
2. **Pre-Referendum Only:** Every covariate must be measured **on or before June 2016** (no post-Brexit data).
3. **Two-Sample Strategy (No Cross-Nation Imputation):** Never impute England-only Tier 2 covariates onto Scotland or Wales. Evaluate Tier 1 on `master_gb_complete.csv` ($n = 378$) and Tier 1+2 on `master_england_complete.csv` ($n = 324$).
4. **Never Flatten Level-2 Into Part 1:** Do not merge `master_regions_level2.csv` flat into Part 1 OLS/LASSO/BMA design matrices (25 regional columns on 11 regions are rank-deficient); use it in Part 2 hierarchical models.
5. **Non-Modeling ID / Target Columns (always exclude from `X`):**
   `Area_Code`, `Area`, `Region_Code`, `Region`, `Electorate`, `log_Electorate` *(optional control)*, `Votes_Cast`, `Valid_Votes`, `Remain`, `Leave`, `Pct_Remain`, `Pct_Leave`, `Prop_Leave`, `Logit_Leave`, `Pct_Turnout`, `Pct_Rejected`.
   *(Note: `Pct_Turnout` is a referendum-day outcome, not a pre-referendum predictor.)*

---

## 3. Shared Modeling & Evaluation Conventions
To ensure every teammate's models drop into **one apples-to-apples comparison table** in the report:
- **Standard Modeling Target:** `Logit_Leave = log(Prop_Leave / (1 - Prop_Leave))` (or Fractional Logistic GLM on `Prop_Leave` with binomial link).
- **Standard Reporting Scale:** Always back-transform predictions to **percentage points (`0–100`)** via `100 * expit(y_hat_logit)` and report:
  - **10-fold CV RMSE (pp)**
  - **10-fold CV MAE (pp)**
  - **10-fold CV $R^2$** (computed on `Pct_Leave`)
- **Identical CV Split:** Always use `KFold(n_splits=10, shuffle=True, random_state=42)` (sorted by `Area_Code` — which the master CSVs already preserve) so every method is evaluated on the exact same folds.
- **Standardization:** Standardize numeric predictors **inside each CV fold** (e.g., `sklearn.pipeline.make_pipeline(StandardScaler(), ...)`) to prevent data leakage.
- **Feature Sets for Clean Comparisons:**
  - `Demo / Socio-Economic` (excludes `MEP_*` and `EU75Leaveshare` — structural drivers)
  - `Full` (includes `MEP_*` and `EU75Leaveshare` — maximum predictive accuracy)

---

## 4. Repository Structure & Hygiene
- **Python Environment:** Managed with `uv` on **Python 3.12** (`.python-version`). Always run via `uv run python ...` or `.venv/bin/python`. If you need a new package (e.g., `pygam`, `pymc`, `factor-analyzer`), add it cleanly with `uv add <pkg>` so `pyproject.toml` and `uv.lock` stay in sync for everyone.
- **Where Files Go:**
  - `notebooks/NN_<topic>.ipynb` — All analysis notebooks (do **not** place new notebooks in the repo root; legacy root drafts `02_gam.ipynb`, `data_work.ipynb`, `hi.ipynb` should be cleaned up/consolidated into `notebooks/`).
  - `src/` — Reusable Python modules & data build scripts.
  - `output/figures/` — Publication-ready plots (`300 dpi`, PNG/PDF, named `NN_<slug>.png`).
  - `output/tables/` — Exported CSV/LaTeX result tables (`NN_<slug>.csv`).
  - `report/` — Final paper source, `references.bib`, and compiled PDF.
- **Git Rules:** Never commit `.venv/`, raw data files, or `.DS_Store`. Work on feature branches and merge cleanly into `main`.

---

## 5. Current Project Status (Keep Updated!)
- **Done:** Unified master datasets built & verified (`0` NaNs, full rank). Prototype notebooks exist for `01_baseline_exploration.ipynb`, `02_part1_penalised_baseline.ipynb`, `03_part1_bma_mcmc.ipynb`, root draft `02_gam.ipynb`, and `BIC_EBIC_model_selection.ipynb` (on branch `origin/bic_ebic_attempt_lana`).
- **Needs Update (Part 1):** Migrate `01`, `02`, `03`, `GAM`, and `BIC/EBIC` onto `master_gb_complete.csv` & `master_england_complete.csv` using the shared 10-fold CV split above.
- **Outstanding (Part 2):** Build `notebooks/04_part2_multilevel_and_latent.ipynb` (random intercepts + ICC, Level-2 regional predictors, random slopes/cross-level interactions, plus optional GMM/Factor/Mixture of Regressions).
- **Outstanding (Report):** Draft the 15-page paper in `report/` following the course guidelines (Abstract, Intro, Related Work ≥ 5 refs, Dataset, Part 1, Part 2, Discussion/Critical Assessment, References).

---

## 6. Project Skills (On-Demand Runbooks)
See `.agents/skills/` for step-by-step team procedures:
- `.agents/skills/evaluate-model/SKILL.md` — Standardized CV evaluation, metrics, and figure/table export.
- `.agents/skills/add-covariate/SKILL.md` — Safe procedure for adding or editing covariates in `src/build_master_datasets.py`.

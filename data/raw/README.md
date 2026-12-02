# Raw Data Inventory & Team Alignment Protocol

All raw data files in `data/raw/` remain untouched and are excluded from Git via `.gitignore` (only this `README.md` is tracked).
- **Download scripts:** `src/fetch_tier1_raw.py` and `src/fetch_tier2_raw.py`
- **Unified merge pipeline:** `uv run python src/build_master_datasets.py`

## Canonical Master Datasets (`data/processed/`)
Built reproducibly from **BFN (2017) + CK + SH + Member 3** with all duplicates/exact collinearities removed, **0 NaNs**, and **strict full column rank**:
1. `data/processed/master_gb_complete.csv` — **378 GB LADs × 86 cols** (`70` modeling features, 11 regions; excludes tiny outliers City of London & Isles of Scilly) — Tier 1 Full-GB modeling.
2. `data/processed/master_england_complete.csv` — **324 England LADs × 123 cols** (`107` modeling features, 9 regions) — Tier 1 + Tier 2 England deep-dive (DfE schools/HE, ethnicity, household size, national identity, passports incl. Dual-EU, 7 IMD 2015 domains, 8 headline crime rates, marriage & religion).
3. `data/processed/master_regions_level2.csv` — **11 GB Macro-Regions × 27 cols** (`0` NaNs) — Level-2 regional predictors (2015 GE shares, turnout diff, relative prices, exports/capita, EU exporters %, and per-capita regional budgets) for Part 2 Hierarchical/Multilevel models.
4. `data/processed/master_subsamples_extra.csv` — **380 LADs × 18 cols** — Partial-coverage extras (`BREXITINDEXNARROW`, `TotalImpactFLWAAYR`, `TREATED_WITHIN_62_DAYS`, smoking, tourism, drug misuse) kept out of main matrices.
5. `data/processed/codebook_master.csv` — Complete 148-variable provenance & summary-stat inventory.

---

## Team Data Alignment Protocol (3-Person Group)
When sourcing covariates independently, follow these 4 rules so everyone's files merge cleanly:
1. **Primary Join Key:** 2016 ONS Local Authority District code (`Area_Code` / `LAD16CD`, e.g., `E06000001`, `S12000036`, `W06000015`). If a DfE/health source uses Upper-Tier LAs ($n=152$), note it clearly so we map via an ONS Lower-Tier → Upper-Tier lookup.
2. **Pre-Referendum Rule:** All covariates must be measured **on or before June 2016** (no post-2016 data to avoid reverse causality).
3. **Two-Sample Modeling Rule (Option 1 — No Naive Imputation Across Devolved Nations):**
   - **Tier 1 (Main GB Model, $n = 380$, $J = 11$ regions):** Must cover **England, Wales, AND Scotland**.
   - **Tier 2 (England / E&W Deep-Dive, $n = 326$ or $n = 348$):** Place England-only or England & Wales-only files in `data/raw/tier2/`. Do **not** naively impute England means onto Scotland/Wales — we evaluate Tier 2 covariates on the dedicated England ($n=326$, 9 regions) / E&W ($n=348$) subsample against the same baseline.

---

## Core Baseline (Model 1 — Full Great Britain, $n = 380$)
| File | Covariates | Time Period | Exact Match to GB ($n=380$) | Source |
| :--- | :--- | :---: | :---: | :--- |
| `brexitevote-ep2017.dta` | Referendum outcome (`Pct_Leave`, `Pct_Turnout`), 64 complete Census/ASHE/EP covariates, NHS cancer wait times (`TREATED_WITHIN_62_DAYS`), tabloid index (`BREXITINDEXNARROW`, $n=185$) | 2001–2016 | **380 / 380** | Becker, Fetzer & Novy (2017), *Economic Policy* |
| `EU-referendum-result-data.csv` | Official UK Electoral Commission counts (incl. NI & Gibraltar; verified 0.0 diff vs. `.dta`) | Jun 2016 | **380 / 380** (+2 UK) | UK Electoral Commission |

---

## Tier 1 — High Quality, Pre-Brexit, Full Great Britain (Main $n = 380$ Model)
| File | New Covariates | Time Period | Exact Match to GB ($n=380$) | Notes / Caveats |
| :--- | :--- | :---: | :---: | :--- |
| `ons_uk_mid2016_population.xls` | **Population density ($\text{people/km}^2$)** (`MYE5`), **Birth rate** & **Net internal UK migration** (`MYE3`), **Sex ratio (% female)** (`MYE2`), **Median age** (`MYE6`) | Mid-2016 | **380 / 380** | Cleanest single file; zero missingness across all GB |
| `nomis_aps_female_employment_2016.csv` | **Female employment rate** (aged 16–64) | Jul 2015–Jun 2016 | **380 / 380** | NOMIS `NM_17_5` (`TYPE464`); check tiny-district suppression (`Isles of Scilly`/`City of London`) |
| `ons_pubs_bars_la_2001_2019.xls` | **Pubs per $\text{km}^2$ (2016)** & **Pub closures (2001–2016)** (all pubs + small pubs `<10` staff) | 2001–2016 | **378 / 380** | Counts rounded to nearest 5 by ONS/IDBR; 2 boundary mismatches to inspect |
| `ukhpi_average_prices_uk.csv` | **Average house price (Jun 2016)** & **10-yr house price growth (2006–2016)** | 2006–2016 | **332 / 380** | Covers Eng, Wales & Scotland; 48 councils merged post-2019 need 2016→2023 code crosswalk to reach 380/380 |

---

## Tier 2 — England ($n = 326$) / England & Wales ($n = 348$) Deep-Dive Extension
*(Evaluated via Option 1: separate England / E&W subsample models, never naively imputed onto Scotland/Wales.)*

| File | New Covariates | Time Period | Granularity & Coverage | Notes / Caveats |
| :--- | :--- | :---: | :---: | :--- |
| `tier2/dfe_schools_pupils_jan2016_la_eng.xlsx` | **Private / Independent school pupil share** (`Table 7b`), Free School Meals (`Table 8a/8b`), Selective/Grammar schools (`Table 7c`) | Jan 2016 | **England Upper-Tier LA ($n=152$)** → maps to 326 Eng LADs | DfE `SFR20/2016`; shire county districts share county-level % |
| `tier2/dfe_ks5_russell_group_2014_15_la_eng.xlsx` | **% progressing to Russell Group (`RUSSELL`), Oxbridge (`OXBRIDGE`), Top-Third HEIs (`TOP_3RD`), and Any HE (`HE`)** (`LA13`) | 2014/15 cohort (pub. 2016) | **England Upper-Tier LA ($n=152$)** → maps to 326 Eng LADs | DfE KS5 Destinations; shire county districts share county-level % |
| `nomis_census2011_ethnicity_ew.csv` | **Ethnicity** (`KS201EW`: % White British, Asian, Black, Mixed, Other) | 2011 Census | **348 / 348 E&W LADs** | Missing 32 Scottish LADs (can upgrade to Tier 1 with `KS201SC`) |
| `nomis_census2011_household_size_ew.csv` | **Household size** (`QS406EW`: avg persons/household, % 1-person households) | 2011 Census | **348 / 348 E&W LADs** | Missing 32 Scottish LADs (can upgrade to Tier 1 with `QS406SC`) |
| `tier2/nomis_census2011_national_identity_ew.csv` | **National identity** (`KS202EW`: % English-only vs. British / Welsh) | 2011 Census | **348 / 348 E&W LADs** | Strong cultural predictor; E&W only |
| `tier2/nomis_census2011_passports_ew.csv` | **Passports held** (`KS205EW`: % UK, % Irish, % Other EU non-voting, % No passport) | 2011 Census | **348 / 348 E&W LADs** | Separates eligible voters from non-voting EU residents + tracks "No passport" |
| `tier2/ons_drug_misuse_deaths_la_ew.xlsx` | **Drug-poisoning & drug-misuse deaths / mortality rates** (filter to 2014–2016!) | 2014–2016 | **305 / 348 E&W LADs** | 2025 boundaries (43 merged councils); noisy rates in tiny districts |

---

## Manual / Pending (Requires Browser Login or Manual Export)
- **Ad Spend (Electoral Commission CSV):** Export from `search.electoralcommission.org.uk` (`EU Referendum 2016`) — nation-level only (`Eng`/`Scot`/`Wales`); use Bartik party-spend or digital-reach interaction.
- **Online Campaign Contact, Social Media Sentiment & Community Trust (BES Wave 8, $N=33,502$):** Free academic login at UK Data Service (`doi:10.5255/UKDA-SN-8202-4`, keyed by `p_oslaua` = exact ONS LAD code).
- **Alcohol Consumption & Crime (2016 vintage):** Manual download from OHID Fingertips (`fingertips.phe.org.uk/profile/alcohol-profile/data`, England-only) / ONS *Year ending June 2016* CSP Crime archive.

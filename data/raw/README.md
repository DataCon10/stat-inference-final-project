# Data Sources & Master Dataset Structure

Raw files in `data/raw/` and `data/raw_SH/` are tracked in Git as read-only inputs. Do not edit raw files directly.

- **Download scripts:** `src/fetch_tier1_raw.py` and `src/fetch_tier2_raw.py`
- **Build canonical master CSVs:** `uv run python src/build_master_datasets.py`

## 1. Dataset Structure: Tier 1, Tier 2 & Level-2 Regions

- **Tier 1 — Full Great Britain (`data/processed/master_gb_complete.csv`, $n = 378$, $70$ features):** Pre-June 2016 district-level covariates available across England, Wales, and Scotland (excludes tiny outliers City of London & Isles of Scilly; $0$ NaNs, full rank).
- **Tier 2 — England Deep-Dive (`data/processed/master_england_complete.csv`, $n = 324$, $107$ features):** Combines all $70$ Tier 1 covariates with $37$ England/E&W-only covariates from devolved agencies. Evaluated in a separate England sample so values are never imputed onto Scotland or Wales ($0$ NaNs, full rank).
- **Level-2 — Macro-Regions (`data/processed/master_regions_level2.csv`, $J = 11$ regions, $25$ columns):** Regional-only predictors kept strictly separate from Part 1 district matrices (avoiding rank deficiency from repeating 11 values across 378 rows) and joined at the region level in Part 2 Multilevel models.
- **Extras & Codebook:** Partial-coverage variables (`BREXITINDEXNARROW`, NHS cancer waits, smoking, tourism, drug misuse) live in `data/processed/master_subsamples_extra.csv` ($380 \times 18$); full provenance and summary stats are in `data/processed/codebook_master.csv` ($146$ variables).

## 2. Data Sources & Covariates Covered

### Baseline & Tier 1 (Full Great Britain, $n = 378$)
| Source | File(s) | Covariates Covered | Vintage |
| :--- | :--- | :--- | :---: |
| Becker, Fetzer & Novy (2017) & Electoral Commission | `data/brexitevote-ep2017.dta`, `data/raw_SH/EU-referendum-result-data.csv` | Referendum vote shares (`Pct_Leave`, `Logit_Leave`), 2001/2011 Census education, industry, housing & migration shares, ASHE pay, 2014 MEP shares, EU funds (`52` features) | 2001–2016 |
| ONS Mid-2016 Population Estimates | `data/raw/ons_uk_mid2016_population.xls` | Log population density (`MYE5`), % female (`MYE2`), median age (`MYE6`), birth rate & net internal migration (`MYE3`) | Mid-2016 |
| NOMIS Annual Population Survey | `data/raw/nomis_aps_female_employment_2016.csv` | Female employment rate aged 16–64 (`NM_17_5`) | Jul 2015–Jun 2016 |
| ONS IDBR Public Houses & Bars | `data/raw/ons_pubs_bars_la_2001_2019.xls` | Pubs per $\text{km}^2$ & per 10k population (2016), total & small-pub (`<10` staff) % change | 2001–2016 |
| HM Land Registry UK HPI | `data/raw/ukhpi_average_prices_uk.csv` | Average house price (Jun 2016) & 10-year house price growth (2006–2016) | 2006–2016 |
| ONS Regional Accounts & Health (`SH`) | `data/preprocessed_SH/gdp.csv`, `life_expectancy.csv`, `subsidies.csv` | GDP per elector & growth, subsidies per elector & growth, male/female life expectancy at birth | 2010–2015 |

### Tier 2 (England Deep-Dive, $n = 324$)
| Source | File(s) | Covariates Covered | Vintage |
| :--- | :--- | :--- | :---: |
| Department for Education (DfE) | `data/raw/tier2/dfe_schools_pupils_jan2016_la_eng.xlsx`, `dfe_ks5_russell_group_2014_15_la_eng.xlsx` | Independent / private school pupil share (`Table 7b`), KS5 progression to Russell Group, Top-Third HEIs & Any HE (`LA13`) | 2014–2016 |
| ONS 2011 Census (`CK` & `EM`) | `nomis_census2011_ethnicity_ew.csv`, `nomis_census2011_household_size_ew.csv`, `tier2/nomis_census2011_national_identity_ew.csv`, `uk_local_authorities_2011_2014.csv` | Ethnicity (`KS201EW`), household size & 1-person households (`QS406EW`), national identity (`KS202EW`), marriage & religion shares | 2011 Census |
| ONS 2011 Census Passports (`SH`) | `data/preprocessed_SH/passport.csv` | 7 non-collinear passport shares including Dual UK-EU / UK-IE / UK-RoW | 2011 Census |
| DCLG English IMD 2015 (`SH`) | `data/preprocessed_SH/imd_*.csv` | 7 distinct IMD 2015 domain average scores (Income, Employment, Education, Health, Crime, Barriers, Living) | 2015 |
| Home Office Recorded Crime (`SH`) | `data/preprocessed_SH/police_crime.csv` | 8 non-overlapping headline police-recorded offence rates per 1k electors | Pre-Jun 2016 |

### Level-2 Macro-Regions ($J = 11$ GB Regions)
| Source | File(s) | Covariates Covered | Vintage |
| :--- | :--- | :--- | :---: |
| Electoral Commission & HMRC (`EM`) | `data/raw/uk_regions_2015.csv` | 2015 General Election party vote shares & turnout, goods exports per capita, % exporting to EU | 2015 |
| HM Treasury PESA (`EM`) | `data/raw/uk_regions_budget_by_function_2014_15.csv` | 11 identifiable regional public expenditure functions converted to £ per capita | 2014/15 |

## 3. Boundary Harmonisation
All district series join on 2016 ONS `Area_Code` (`LAD16CD`). Inside `src/build_master_datasets.py`, newer releases are mapped back to 2016 codes via: (1) **6 1-to-1 ONS code renames** (Fife, Perth & Kinross, Glasgow, North Lanarkshire, Barnsley, Sheffield; plus 2 pre-2013 DfE codes for Northumberland & Gateshead), (2) **12 post-2019 unitary council mergers** so UK HPI covers all 42 merged districts (`378/378`), and (3) **Upper-Tier → Lower-Tier county mapping** (`E07 -> E10`) assigning 152 Upper-Tier DfE education figures to 201 shire districts.

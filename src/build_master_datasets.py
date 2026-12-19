"""
build_master_datasets.py
------------------------
Unified, deduplicated data-merging pipeline combining ALL three team members'
raw/preprocessed sources (leaving every raw file untouched):

  Base:     data/brexitevote-ep2017.dta (Becker, Fetzer & Novy, 2017)
  CK:       data/raw/ & data/raw/tier2/ (ONS Pop/Pubs, NOMIS APS/Census, UK HPI, DfE 2016)
  SH:       data/preprocessed_SH/       (GDP, Life Expectancy, Subsidies, Passports, IMD 2015, Crime, Tourism, Smoking)
  EM:       data/raw/uk_local_authorities_2011_2014.csv, uk_regions_2015.csv, uk_regions_budget_by_function_2014_15.csv

Outputs in data/processed/:
  1. master_gb_complete.csv        (n = 378 GB LADs, 11 regions, 0 NaNs — Tier 1 Full-GB covariates)
  2. master_england_complete.csv   (n = 324 Eng LADs, 9 regions, 0 NaNs — Tier 1 + Tier 2 England/E&W covariates)
  3. master_regions_level2.csv     (J = 11 GB Macro-Regions, 0 NaNs — Level-2 predictors for Part 2 Multilevel)
  4. master_subsamples_extra.csv   (n = 380 GB LADs — partial-coverage extras kept out of main matrices)
  5. codebook_master.csv           (Complete deduplicated inventory with provenance & summary stats)

Run with:
    uv run python src/build_master_datasets.py
"""

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
TIER2 = RAW / "tier2"
PRE_SH = DATA / "preprocessed_SH"
PROC = DATA / "processed"
PROC.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Shared ONS 2016 -> 2019-2023 Geography Crosswalk (aligned with SH's pipeline)
# ---------------------------------------------------------------------------
RENAMED_16_TO_NEW = {
    "S12000015": "S12000047",  # Fife
    "S12000024": "S12000048",  # Perth and Kinross
    "S12000046": "S12000049",  # Glasgow City
    "S12000044": "S12000050",  # North Lanarkshire
    "E08000016": "E08000038",  # Barnsley
    "E08000019": "E08000039",  # Sheffield
}
_MERGERS_NEW_TO_16 = {
    "E06000058": ["E06000028", "E06000029", "E07000048"],                           # BCP (2019)
    "E06000059": ["E07000049", "E07000050", "E07000051", "E07000052", "E07000053"], # Dorset (2019)
    "E07000245": ["E07000201", "E07000204"],                                        # West Suffolk (2019)
    "E07000244": ["E07000205", "E07000206"],                                        # East Suffolk (2019)
    "E07000246": ["E07000190", "E07000191"],                                        # Somerset W&T (2019)
    "E06000060": ["E07000004", "E07000005", "E07000006", "E07000007"],              # Buckinghamshire (2020)
    "E06000061": ["E07000150", "E07000152", "E07000153", "E07000156"],              # N Northants (2021)
    "E06000062": ["E07000151", "E07000154", "E07000155"],                           # W Northants (2021)
    "E06000063": ["E07000026", "E07000028", "E07000029"],                           # Cumberland (2023)
    "E06000064": ["E07000027", "E07000030", "E07000031"],                           # Westmorland & Furness (2023)
    "E06000065": [f"E070001{i}" for i in range(63, 70)],                            # North Yorkshire (2023)
    "E06000066": ["E07000187", "E07000188", "E07000189", "E07000246"],              # Somerset (2023)
}
SUCCESSOR_16_TO_NEW = {old: new for new, olds in _MERGERS_NEW_TO_16.items() for old in olds}

TINY_OUTLIERS = {"City of London", "Isles of Scilly"}

# Exact algebraic duplicates / reference categories in Becker, Fetzer & Novy (2017)
BFN_ALGEBRAIC_DUPS = {
    "EU_2001Migrantshare", "NONEU_2001Migrantshare",
    "EU_Migrantgrowth", "NONEU_Migrantgrowth",
    "ResidentAge45to59share", "quall1_2001_sh", "quall1_sh_growth", "PrivateRentedshare2001",
    "mean_hourly_pay2005", "mean_hourly_pay_growth",
    "PublicEmployment2009", "unqualifiedsharechange",
}
BFN_PARTIAL_COLS = {
    "BREXITINDEXNARROW", "iqrpayGrowth", "eufundspercapitapayment13", "iqrpay2005",
    "PRCP_AMT22", "PRCP_AMT23", "anyrain22", "anyrain23", "CommutingToLondon",
    "umemployment_rate_aps", "self_employment_rate_aps", "life_sat_mean", "life_sat_cv",
    "economic_activity_rate_aps2015", "TotalImpactFLWAAYR", "TREATED_WITHIN_62_DAYS",
}


def resolve_to_2023_code(code16: str, available: set[str]) -> str | None:
    """Resolve a 2016 LAD code to its exact, renamed, or post-2019 successor code."""
    if code16 in available:
        return code16
    if code16 in RENAMED_16_TO_NEW and RENAMED_16_TO_NEW[code16] in available:
        return RENAMED_16_TO_NEW[code16]
    cur = code16
    for _ in range(3):
        nxt = SUCCESSOR_16_TO_NEW.get(cur)
        if not nxt:
            break
        if nxt in available:
            return nxt
        cur = nxt
    return None


# ---------------------------------------------------------------------------
# 0. Base: Becker, Fetzer & Novy (2017)
# ---------------------------------------------------------------------------
def load_base_bfn() -> tuple[pd.DataFrame, pd.DataFrame]:
    dta_path = DATA / "brexitevote-ep2017.dta"
    if not dta_path.exists():
        dta_path = RAW / "brexitevote-ep2017.dta"
    raw_bfn = pd.read_stata(dta_path)
    raw_bfn = raw_bfn[raw_bfn["Pct_Leave"].notna()].rename(columns={"code": "Area_Code"}).copy()
    raw_bfn = raw_bfn.drop(columns=[c for c in raw_bfn.columns if c.startswith(("rr_", "cc_"))])

    p = raw_bfn["Leave"] / raw_bfn["Valid_Votes"]
    raw_bfn["Prop_Leave"] = p
    raw_bfn["Logit_Leave"] = np.log(p / (1.0 - p))
    raw_bfn["log_Electorate"] = np.log(raw_bfn["Electorate"])
    raw_bfn = raw_bfn.sort_values(["Region", "Area_Code"]).reset_index(drop=True)

    # Save BFN partial columns separately for subsamples_extra
    partial_keep = ["Area_Code", "BREXITINDEXNARROW", "TotalImpactFLWAAYR", "TREATED_WITHIN_62_DAYS",
                    "umemployment_rate_aps", "life_sat_mean", "PRCP_AMT23"]
    bfn_partial = raw_bfn[[c for c in partial_keep if c in raw_bfn.columns]].copy()

    # Keep only clean zero-missingness, non-duplicated BFN columns for main master tables
    drop_cols = (BFN_ALGEBRAIC_DUPS | BFN_PARTIAL_COLS | {"id"}) & set(raw_bfn.columns)
    bfn_clean = raw_bfn.drop(columns=list(drop_cols)).copy()
    return bfn_clean, bfn_partial


# ---------------------------------------------------------------------------
# Tier 1 Loaders (Full Great Britain — CK + SH)
# ---------------------------------------------------------------------------
def load_ck_mid2016_pop() -> tuple[pd.DataFrame, dict[str, str]]:
    path = RAW / "ons_uk_mid2016_population.xls"
    mye2_all = pd.read_excel(path, sheet_name="MYE2 - All", skiprows=4)
    mye2_f = pd.read_excel(path, sheet_name="MYE2 - F", skiprows=4)
    mye3 = pd.read_excel(path, sheet_name="MYE3", skiprows=4)
    mye5 = pd.read_excel(path, sheet_name="MYE5", skiprows=4)
    mye6 = pd.read_excel(path, sheet_name="MYE6", skiprows=4)

    # Extract England E07 -> E10 parent county map for DfE upper-tier education tables
    e07_to_e10: dict[str, str] = {}
    cur_e10 = None
    for _, r in mye2_all.iterrows():
        c = str(r["Code"]).strip()
        if c.startswith("E10"):
            cur_e10 = c
        elif c.startswith("E07") and cur_e10:
            e07_to_e10[c] = cur_e10
        elif c.startswith(("E12", "E92", "W92", "S92", "N92")):
            cur_e10 = None

    def prep(d):
        d = d.copy()
        d["Area_Code"] = d["Code"].astype(str).str.strip()
        return d

    m2a = prep(mye2_all)[["Area_Code", "All ages"]].rename(columns={"All ages": "pop_total_2016"})
    m2f = prep(mye2_f)[["Area_Code", "All ages"]].rename(columns={"All ages": "pop_female_2016"})
    m3 = prep(mye3)[["Area_Code", "Births", "Internal Migration Net"]].copy()
    m3["births_2016"] = pd.to_numeric(m3["Births"], errors="coerce")
    m3["net_internal_mig_2016"] = pd.to_numeric(m3["Internal Migration Net"], errors="coerce")
    m5 = prep(mye5)[["Area_Code", "Area (sq km)", "2016 people per sq. km"]].rename(
        columns={"Area (sq km)": "area_sqkm", "2016 people per sq. km": "pop_density_2016"}
    )
    m6 = prep(mye6)[["Area_Code", "Mid-2016"]].rename(columns={"Mid-2016": "median_age_2016"})

    out = (
        m2a.merge(m2f, on="Area_Code", how="inner")
        .merge(m3[["Area_Code", "births_2016", "net_internal_mig_2016"]], on="Area_Code", how="left")
        .merge(m5, on="Area_Code", how="left")
        .merge(m6, on="Area_Code", how="left")
    )
    for col in ["pop_total_2016", "pop_female_2016", "area_sqkm", "pop_density_2016", "median_age_2016"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out["pop_log_density_2016"] = np.log(out["pop_density_2016"])
    out["pct_female_2016"] = 100.0 * out["pop_female_2016"] / out["pop_total_2016"]
    out["birth_rate_per1000_2016"] = 1000.0 * out["births_2016"] / out["pop_total_2016"]
    out["net_internal_mig_per1000_2016"] = 1000.0 * out["net_internal_mig_2016"] / out["pop_total_2016"]

    keep = [
        "Area_Code", "pop_total_2016", "area_sqkm",
        "pop_density_2016", "pop_log_density_2016",
        "pct_female_2016", "median_age_2016",
        "birth_rate_per1000_2016", "net_internal_mig_per1000_2016",
    ]
    return out[keep].drop_duplicates("Area_Code"), e07_to_e10


def load_ck_pubs() -> pd.DataFrame:
    df = pd.read_excel(RAW / "ons_pubs_bars_la_2001_2019.xls", sheet_name="Pubs size LA", skiprows=2)
    df["Area_Code"] = df["Area code"].astype(str).str.strip().replace({"S12000047": "S12000015", "S12000048": "S12000024"})
    scol = "Number of employees in public house or bar"
    a = df[df[scol] == "Any number of employees"][["Area_Code", 2001, 2016]].rename(columns={2001: "pubs_2001", 2016: "pubs_2016"})
    s = df[df[scol] == "Fewer than 10"][["Area_Code", 2001, 2016]].rename(columns={2001: "small_2001", 2016: "small_2016"})
    out = a.merge(s, on="Area_Code", how="outer")
    for c in ["pubs_2001", "pubs_2016", "small_2001", "small_2016"]:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out["pub_pct_change_2001_2016"] = 100.0 * (out["pubs_2016"] - out["pubs_2001"]) / out["pubs_2001"].replace(0, np.nan)
    out["small_pub_pct_change_2001_2016"] = 100.0 * (out["small_2016"] - out["small_2001"]) / out["small_2001"].replace(0, np.nan)
    return out[["Area_Code", "pubs_2016", "pub_pct_change_2001_2016", "small_pub_pct_change_2001_2016"]].drop_duplicates("Area_Code")


def load_ck_female_emp() -> pd.DataFrame:
    df = pd.read_csv(RAW / "nomis_aps_female_employment_2016.csv")
    df = df[df["MEASURES_NAME"] == "Variable"].copy()
    df["Area_Code"] = df["GEOGRAPHY_CODE"].astype(str).str.strip()
    df["female_emp_rate_2016"] = pd.to_numeric(df["OBS_VALUE"], errors="coerce")
    return df[["Area_Code", "female_emp_rate_2016"]].drop_duplicates("Area_Code")


def load_ck_ukhpi(target_codes: pd.Series) -> pd.DataFrame:
    """Load UK HPI June 2016 price & 2006-2016 growth, resolving post-2019 merged councils via SH's crosswalk."""
    df = pd.read_csv(RAW / "ukhpi_average_prices_uk.csv", usecols=["Date", "Area_Code", "Average_Price"])
    df["Area_Code"] = df["Area_Code"].astype(str).str.strip()
    p16 = df[df["Date"] == "2016-06-01"].set_index("Area_Code")["Average_Price"].to_dict()
    p06 = df[df["Date"] == "2006-06-01"].set_index("Area_Code")["Average_Price"].to_dict()
    avail = set(p16.keys())

    rows = []
    for c16 in target_codes:
        matched = resolve_to_2023_code(c16, avail)
        v16 = float(p16[matched]) if matched and pd.notna(p16.get(matched)) else np.nan
        v06 = float(p06[matched]) if matched and pd.notna(p06.get(matched)) else np.nan
        g = 100.0 * (v16 - v06) / v06 if pd.notna(v16) and pd.notna(v06) and v06 > 0 else np.nan
        rows.append({"Area_Code": c16, "house_price_jun2016": v16, "house_price_growth_2006_2016": g})
    return pd.DataFrame(rows)


def load_sh_tier1() -> pd.DataFrame:
    """SH Tier 1 Full-GB covariates: GDP, Life Expectancy, Subsidies (drops *_geo & duplicate density)."""
    gdp = pd.read_csv(PRE_SH / "gdp.csv").rename(columns={"lad16cd": "Area_Code"})
    le = pd.read_csv(PRE_SH / "life_expectancy.csv").rename(columns={"lad16cd": "Area_Code"})
    subs = pd.read_csv(PRE_SH / "subsidies.csv").rename(columns={"lad16cd": "Area_Code"})
    return (
        gdp[["Area_Code", "gdp_2015_per_elector", "gdp_growth_2010_2015"]]
        .merge(le[["Area_Code", "le_female_2013_15", "le_male_2013_15"]], on="Area_Code", how="outer")
        .merge(subs[["Area_Code", "subs_2015_per_elector", "subs_growth_2010_2015"]], on="Area_Code", how="outer")
    )


# ---------------------------------------------------------------------------
# Tier 2 Loaders (England / E&W Complete — CK + SH + EM)
# ---------------------------------------------------------------------------
def load_ck_tier2_census_and_dfe(eng_codes: pd.Series, e07_to_e10: dict[str, str]) -> pd.DataFrame:
    # 1. Ethnicity (KS201EW)
    eth = pd.read_csv(RAW / "nomis_census2011_ethnicity_ew.csv")
    eth = eth[eth["MEASURES_NAME"] == "Percent"]
    p_eth = eth.pivot_table(index="GEOGRAPHY_CODE", columns="CELL_NAME", values="OBS_VALUE", aggfunc="first")
    black_col = [c for c in p_eth.columns if c.startswith("Black") and ":" not in c][0]
    df_eth = pd.DataFrame({
        "Area_Code": p_eth.index,
        "pct_white_british_2011": p_eth["White: English/Welsh/Scottish/Northern Irish/British"].values,
        "pct_asian_2011": p_eth["Asian/Asian British"].values,
        "pct_black_2011": p_eth[black_col].values,
    })

    # 2. Household Size (QS406EW)
    hh = pd.read_csv(RAW / "nomis_census2011_household_size_ew.csv")
    hh = hh[hh["MEASURES_NAME"] == "Percent"]
    p_hh = hh.pivot_table(index="GEOGRAPHY_CODE", columns="CELL_NAME", values="OBS_VALUE", aggfunc="first")
    weights = {
        "1 person in household": 1, "2 people in household": 2, "3 people in household": 3,
        "4 people in household": 4, "5 people in household": 5, "6 people in household": 6,
        "7 people in household": 7, "8 or more people in household": 8,
    }
    df_hh = pd.DataFrame({
        "Area_Code": p_hh.index,
        "avg_household_size_2011": (sum(p_hh[k] * w for k, w in weights.items()) / 100.0).values,
        "pct_one_person_hh_2011": p_hh["1 person in household"].values,
    })

    # 3. National Identity (KS202EW)
    nid = pd.read_csv(TIER2 / "nomis_census2011_national_identity_ew.csv")
    p_nid = nid.pivot_table(index="GEOGRAPHY_CODE", columns="CELL_NAME", values="OBS_VALUE", aggfunc="first")
    df_nid = pd.DataFrame({
        "Area_Code": p_nid.index,
        "pct_english_only_2011": p_nid["English only identity"].values,
        "pct_british_only_2011": p_nid["British only identity"].values,
    })

    # 4. DfE Jan 2016 Independent Schools & KS5 2014/15 Russell Group (mapped Upper -> Lower Tier)
    t7b = pd.read_excel(TIER2 / "dfe_schools_pupils_jan2016_la_eng.xlsx", sheet_name="Table 7b", header=None)
    t7b_rows = t7b[t7b[1].astype(str).str.match(r"^E(06|08|09|10)\d{6}$", na=False)].copy()
    priv = pd.DataFrame({
        "Upper_LA_Code": t7b_rows[1].astype(str).str.strip().replace({"E06000048": "E06000057", "E08000020": "E08000037"}),
        "DfE_LA_Num": pd.to_numeric(t7b_rows[2], errors="coerce").astype("Int64").astype(str),
        "pct_private_school_2016": 100.0 * pd.to_numeric(t7b_rows[16], errors="coerce") / pd.to_numeric(t7b_rows[18], errors="coerce"),
    })
    la13 = pd.read_excel(TIER2 / "dfe_ks5_russell_group_2014_15_la_eng.xlsx", sheet_name="LA13", skiprows=2)
    la13_clean = pd.DataFrame({
        "DfE_LA_Num": la13["CODE"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True),
        "pct_russell_group_2015": pd.to_numeric(la13["RUSSELL"], errors="coerce"),
        "pct_top3rd_he_2015": pd.to_numeric(la13["TOP_3RD"], errors="coerce"),
        "pct_any_he_2015": pd.to_numeric(la13["HE"], errors="coerce"),
    })
    utla = priv.merge(la13_clean, on="DfE_LA_Num", how="left").drop(columns=["DfE_LA_Num"])
    mapper = pd.DataFrame({"Area_Code": eng_codes})
    mapper["Upper_LA_Code"] = mapper["Area_Code"].map(lambda c: e07_to_e10.get(c, c))
    df_dfe = mapper.merge(utla, on="Upper_LA_Code", how="left").drop(columns=["Upper_LA_Code"])

    return (
        df_dfe.merge(df_eth, on="Area_Code", how="left")
        .merge(df_hh, on="Area_Code", how="left")
        .merge(df_nid, on="Area_Code", how="left")
    )


def load_sh_tier2_curated() -> pd.DataFrame:
    """Curated, non-collinear SH Tier 2 covariates for England: Passports (incl. Dual-EU), IMD 2015, Headline Crime."""
    # 1. Passports (omit exact linear sums pass_uk_only_sh & pass_any_passport_sh)
    ps = pd.read_csv(PRE_SH / "passport.csv").rename(columns={"lad16cd": "Area_Code"})
    ps_cols = [
        "Area_Code", "pass_dual_uk_eu_sh", "pass_dual_uk_ie_sh", "pass_dual_uk_row_sh",
        "pass_eu_only_sh", "pass_irish_sh", "pass_none_sh", "pass_row_only_sh",
    ]
    ps = ps[ps_cols]

    # 2. IMD 2015 — 7 distinct domain average scores (omits overall composite R^2=0.993 & 3x redundant LSOA cols)
    imd_files = [
        ("imd_income.csv", "imd_income_average_score"),
        ("imd_employment.csv", "imd_employment_average_score"),
        ("imd_education.csv", "imd_education_average_score"),
        ("imd_health.csv", "imd_health_average_score"),
        ("imd_crime.csv", "imd_crime_average_score"),
        ("imd_barriers.csv", "imd_barriers_average_score"),
        ("imd_living.csv", "imd_living_average_score"),
    ]
    imd = pd.read_csv(PRE_SH / imd_files[0][0]).rename(columns={"lad16cd": "Area_Code"})[["Area_Code", imd_files[0][1]]]
    for fname, col in imd_files[1:]:
        d = pd.read_csv(PRE_SH / fname).rename(columns={"lad16cd": "Area_Code"})[["Area_Code", col]]
        imd = imd.merge(d, on="Area_Code", how="outer")

    # 3. Police Recorded Crime — 8 clean, non-overlapping headline offence rates per 1k electors
    cr = pd.read_csv(PRE_SH / "police_crime.csv").rename(columns={"lad16cd": "Area_Code"})
    cr_cols = [
        "Area_Code",
        "crime_violence_against_the_person_per1k_electors",
        "crime_sexual_offences_per1k_electors",
        "crime_robbery_per1k_electors",
        "crime_burglary_per1k_electors",
        "crime_vehicle_offences_per1k_electors",
        "crime_criminal_damage_and_arson_per1k_electors",
        "crime_drug_offences_per1k_electors",
        "crime_public_order_offences_per1k_electors",
    ]
    cr = cr[cr_cols]

    return ps.merge(imd, on="Area_Code", how="outer").merge(cr, on="Area_Code", how="outer")


def load_em_tier2_lad() -> pd.DataFrame:
    """EM unique E&W LAD covariates (Marriage & Religion — drops duplicates of age/qual/ethnicity/house price)."""
    la = pd.read_csv(RAW / "uk_local_authorities_2011_2014.csv").rename(columns={"la_code": "Area_Code"})
    keep = ["Area_Code", "married_pct_2011", "christian_pct_2011", "no_religion_pct_2011", "muslim_pct_2011"]
    return la[keep].drop_duplicates("Area_Code")


# ---------------------------------------------------------------------------
# Level-2 Macro-Region Table (J = 11 GB Regions — EM Regional Files)
# ---------------------------------------------------------------------------
def build_level2_regions(gb_full380: pd.DataFrame) -> pd.DataFrame:
    reg_agg = (
        gb_full380.groupby(["Region_Code", "Region"], as_index=False)
        .agg(
            n_lads=("Area_Code", "count"),
            region_pop_2016=("pop_total_2016", "sum"),
            region_electorate_2016=("Electorate", "sum"),
            region_votes_cast=("Votes_Cast", "sum"),
            region_valid_votes=("Valid_Votes", "sum"),
            region_leave_votes=("Leave", "sum"),
        )
    )
    reg_agg["region_pct_leave_2016"] = 100.0 * reg_agg["region_leave_votes"] / reg_agg["region_valid_votes"]
    reg_agg["region_turnout_2016"] = 100.0 * reg_agg["region_votes_cast"] / reg_agg["region_electorate_2016"]

    r15 = pd.read_csv(RAW / "uk_regions_2015.csv").rename(columns={"ons_code": "Region_Code"})
    # Note: excludes 4 empty cols, England-only gps_per_100k_2014, and unvalidated flat rel_price_level_2016 (98.7 across all 8 non-London Eng regions)
    r15_keep = [
        "Region_Code",
        "con_share_ge2015", "lab_share_ge2015", "ld_share_ge2015", "ukip_share_ge2015", "turnout_ge2015",
        "goods_exports_2015_gbp_m", "pct_exporters_to_eu_2015",
    ]
    bud = pd.read_csv(RAW / "uk_regions_budget_by_function_2014_15.csv").rename(columns={"ons_code": "Region_Code"})

    out = reg_agg.merge(r15[r15_keep], on="Region_Code", how="left").merge(
        bud.drop(columns=["region"]), on="Region_Code", how="left"
    )
    out["goods_exports_percap_2015"] = (1e6 * pd.to_numeric(out["goods_exports_2015_gbp_m"], errors="coerce")) / out["region_pop_2016"]
    out = out.drop(columns=["goods_exports_2015_gbp_m"])

    # Convert raw £ millions regional budgets to £ per capita (avoids population-size confounding!)
    budget_map = {
        "total": "spend_percap_total",
        "health": "spend_percap_health",
        "education": "spend_percap_education",
        "social_protection": "spend_percap_social_protection",
        "economic_affairs": "spend_percap_economic_affairs",
        "housing_and_community_amenities": "spend_percap_housing_community",
        "recreation_culture_and_religion": "spend_percap_culture_recreation",
        "public_order_and_safety": "spend_percap_public_order",
        "environment_protection": "spend_percap_environment",
        "defence": "spend_percap_defence",
        "general_public_services": "spend_percap_general_public",
    }
    for raw_c, new_c in budget_map.items():
        out[new_c] = (1e6 * pd.to_numeric(out[raw_c], errors="coerce")) / out["region_pop_2016"]
    out = out.drop(columns=list(budget_map.keys()) + ["region_votes_cast", "region_valid_votes", "region_leave_votes"])
    return out.sort_values("Region_Code").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Tier 3 / Partial Subsample Extras (kept separate so main models have 0 NaNs)
# ---------------------------------------------------------------------------
def build_subsamples_extra(bfn_base: pd.DataFrame, bfn_partial: pd.DataFrame) -> pd.DataFrame:
    # SH Smoking (201/380) & Curated Tourism (341/380)
    smk = pd.read_csv(PRE_SH / "smoking.csv").rename(columns={"lad16cd": "Area_Code"})[
        ["Area_Code", "smoke_current_smoker_persons_pct", "smoke_never_smoked_persons_pct"]
    ]
    tour = pd.read_csv(PRE_SH / "tourism.csv").rename(columns={"lad16cd": "Area_Code"})[
        ["Area_Code", "tour_nights_from_europe_pct", "tour_spend_from_europe_pct",
         "tour_nights_holiday_pct", "tour_nights_business_pct"]
    ]
    # CK Drug Misuse Deaths (189/326) & Oxbridge (219/326)
    t6 = pd.read_excel(TIER2 / "ons_drug_misuse_deaths_la_ew.xlsx", sheet_name="Table 6", skiprows=5)
    rate_col = [c for c in t6.columns if "2013 to 2015" in str(c) and "Rate" in str(c)][0]
    drugs = pd.DataFrame({
        "Area_Code": t6[t6.columns[0]].astype(str).str.strip(),
        "drug_misuse_rate_2013_15": pd.to_numeric(t6[rate_col], errors="coerce"),
    })
    drugs = drugs[drugs["Area_Code"].str.match(r"^[EW]\d{8}$", na=False)].drop_duplicates("Area_Code")

    out = (
        bfn_base[["Area_Code", "Area", "Region", "Pct_Leave", "Logit_Leave"]]
        .merge(bfn_partial, on="Area_Code", how="left")
        .merge(smk, on="Area_Code", how="left")
        .merge(tour, on="Area_Code", how="left")
        .merge(drugs, on="Area_Code", how="left")
    )
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    bfn_clean, bfn_partial = load_base_bfn()
    pop, e07_to_e10 = load_ck_mid2016_pop()
    pubs = load_ck_pubs()
    femp = load_ck_female_emp()
    hpi = load_ck_ukhpi(bfn_clean["Area_Code"])
    sh_t1 = load_sh_tier1()

    # Combine all Tier 1 Full-GB sources on all 380 rows first (for region aggregation & extras)
    gb_380 = (
        bfn_clean.merge(pop, on="Area_Code", how="left")
        .merge(pubs, on="Area_Code", how="left")
        .merge(femp, on="Area_Code", how="left")
        .merge(hpi, on="Area_Code", how="left")
        .merge(sh_t1, on="Area_Code", how="left")
    )
    gb_380["pubs_per_sqkm_2016"] = gb_380["pubs_2016"] / gb_380["area_sqkm"]
    gb_380["pubs_per_10k_pop_2016"] = 10000.0 * gb_380["pubs_2016"] / gb_380["pop_total_2016"]
    # Drop raw total counts & raw density (keep pop_log_density_2016 + per-capita/per-sqkm rates & Electorate)
    gb_380_model = gb_380.drop(columns=["pop_total_2016", "area_sqkm", "pubs_2016", "pop_density_2016"])

    # 1. Master GB Complete (n = 378 — drops City of London & Isles of Scilly -> ZERO NaNs!)
    gb_complete = gb_380_model[~gb_380_model["Area"].isin(TINY_OUTLIERS)].reset_index(drop=True)
    gb_nans = gb_complete.isna().sum()
    assert gb_nans.sum() == 0, f"Unexpected NaNs in master_gb_complete:\n{gb_nans[gb_nans > 0]}"
    gb_complete.to_csv(PROC / "master_gb_complete.csv", index=False)

    # 2. Master England Complete (n = 324 — ZERO NaNs across BFN + CK + SH + EM!)
    eng_base = gb_complete[gb_complete["Area_Code"].str.startswith("E")].reset_index(drop=True)
    ck_t2 = load_ck_tier2_census_and_dfe(eng_base["Area_Code"], e07_to_e10)
    sh_t2 = load_sh_tier2_curated()
    em_t2 = load_em_tier2_lad()

    eng_complete = (
        eng_base.merge(ck_t2, on="Area_Code", how="left")
        .merge(sh_t2, on="Area_Code", how="left")
        .merge(em_t2, on="Area_Code", how="left")
    )
    eng_nans = eng_complete.isna().sum()
    assert eng_nans.sum() == 0, f"Unexpected NaNs in master_england_complete:\n{eng_nans[eng_nans > 0]}"
    eng_complete.to_csv(PROC / "master_england_complete.csv", index=False)

    # 3. Level-2 Regions Table (J = 11 GB Regions — ZERO NaNs!)
    regions_l2 = build_level2_regions(gb_380)
    reg_nans = regions_l2.isna().sum()
    assert reg_nans.sum() == 0, f"Unexpected NaNs in master_regions_level2:\n{reg_nans[reg_nans > 0]}"
    regions_l2.to_csv(PROC / "master_regions_level2.csv", index=False)

    # 4. Partial Subsample Extras (n = 380)
    subsamples = build_subsamples_extra(bfn_clean, bfn_partial)
    subsamples.to_csv(PROC / "master_subsamples_extra.csv", index=False)

    # 5. Master Codebook (provenance, tier, summary stats)
    ck_t1_cols = {"pop_log_density_2016", "pct_female_2016", "median_age_2016",
                  "birth_rate_per1000_2016", "net_internal_mig_per1000_2016", "female_emp_rate_2016",
                  "pubs_per_sqkm_2016", "pubs_per_10k_pop_2016", "pub_pct_change_2001_2016",
                  "small_pub_pct_change_2001_2016", "house_price_jun2016", "house_price_growth_2006_2016"}
    sh_t1_cols = set(sh_t1.columns) - {"Area_Code"}
    ck_t2_cols = set(ck_t2.columns) - {"Area_Code"}
    sh_t2_cols = set(sh_t2.columns) - {"Area_Code"}
    em_t2_cols = set(em_t2.columns) - {"Area_Code"}
    id_target = {"Area_Code", "Area", "Region_Code", "Region", "Electorate", "log_Electorate",
                 "Votes_Cast", "Valid_Votes", "Remain", "Leave", "Pct_Remain", "Pct_Leave",
                 "Prop_Leave", "Logit_Leave", "Pct_Turnout", "Pct_Rejected"}

    COL_META = {
        # ID / Outcome (16)
        "Region_Code": ("2016 ONS Macro-Region code (J = 11 GB regions)", "Electoral Commission / ONS"),
        "Region": ("Great Britain macro-region name (11 regions)", "Electoral Commission / ONS"),
        "Area_Code": ("2016 ONS Local Authority District code (LAD16CD)", "Electoral Commission / ONS"),
        "Area": ("Local Authority District name", "Electoral Commission / ONS"),
        "Electorate": ("Registered electorate on 23 June 2016", "UK Electoral Commission (2016)"),
        "log_Electorate": ("Natural log of registered electorate", "UK Electoral Commission (2016)"),
        "Votes_Cast": ("Total ballots cast (valid + rejected)", "UK Electoral Commission (2016)"),
        "Valid_Votes": ("Total valid Remain + Leave votes cast", "UK Electoral Commission (2016)"),
        "Remain": ("Total valid votes for Remain", "UK Electoral Commission (2016)"),
        "Leave": ("Total valid votes for Leave", "UK Electoral Commission (2016)"),
        "Pct_Remain": ("Remain vote share (%, 0-100)", "UK Electoral Commission (2016)"),
        "Pct_Leave": ("Leave vote share (%, 0-100)", "UK Electoral Commission (2016)"),
        "Prop_Leave": ("Leave vote proportion (Leave / Valid Votes, 0-1)", "UK Electoral Commission (2016)"),
        "Logit_Leave": ("Log-odds Leave share: log(Prop_Leave / (1 - Prop_Leave))", "UK Electoral Commission (2016)"),
        "Pct_Turnout": ("Referendum turnout (% of electorate; excluded from X)", "UK Electoral Commission (2016)"),
        "Pct_Rejected": ("Rejected ballots (% of votes cast; excluded from X)", "UK Electoral Commission (2016)"),
        # Baseline Political (8)
        "EU75Leaveshare": ("1975 EEC Referendum Leave vote share (0-1)", "BFN (2017) / Electoral Commission"),
        "MEP_Turnout": ("2014 European Parliament election turnout (%)", "BFN (2017) / Electoral Commission"),
        "MEP_ConPct": ("2014 EP election Conservative vote share (%)", "BFN (2017) / Electoral Commission"),
        "MEP_LabPct": ("2014 EP election Labour vote share (%)", "BFN (2017) / Electoral Commission"),
        "MEP_LDPct": ("2014 EP election Liberal Democrat vote share (%)", "BFN (2017) / Electoral Commission"),
        "MEP_UKIPPct": ("2014 EP election UKIP vote share (%)", "BFN (2017) / Electoral Commission"),
        "MEP_GreenPct": ("2014 EP election Green Party vote share (%)", "BFN (2017) / Electoral Commission"),
        "MEP_BNPPct": ("2014 EP election BNP vote share (%)", "BFN (2017) / Electoral Commission"),
        # Baseline Demo (44)
        "pensionergrowth20012011": ("Growth in population aged 60+ (2001-2011)", "BFN (2017) / ONS-NRS Census"),
        "ResidentAge30to44share": ("Share of residents aged 30-44 (2001)", "BFN (2017) / ONS-NRS Census"),
        "ResidentAge60plusshare": ("Share of residents aged 60+ (2001)", "BFN (2017) / ONS-NRS Census"),
        "ResidentUnder30share": ("Share of residents aged under 30 (2001)", "BFN (2017) / ONS-NRS Census"),
        "median_hourly_pay2005": ("Median gross hourly pay in GBP (2005)", "BFN (2017) / ONS ASHE"),
        "median_hourly_pay_growth": ("Median hourly pay growth (2005-2015)", "BFN (2017) / ONS ASHE"),
        "Total_EconomyEU_dependence": ("Local economy share of value added exported to EU (2010)", "BFN (2017) / Springford et al."),
        "noqual_2001_sh": ("Share of residents with no qualifications (2001)", "BFN (2017) / ONS-NRS Census"),
        "quall2_2001_sh": ("Share of residents with Level-2 qualifications (2001)", "BFN (2017) / ONS-NRS Census"),
        "quall3_2001_sh": ("Share of residents with Level-3 qualifications (2001)", "BFN (2017) / ONS-NRS Census"),
        "quall4plus_2001_sh": ("Share of residents with Level-4+ / degree qual. (2001)", "BFN (2017) / ONS-NRS Census"),
        "noqual_sh_growth": ("Change in no-qualifications share (2001-2011)", "BFN (2017) / ONS-NRS Census"),
        "quall2_sh_growth": ("Change in Level-2 qualifications share (2001-2011)", "BFN (2017) / ONS-NRS Census"),
        "quall3_sh_growth": ("Change in Level-3 qualifications share (2001-2011)", "BFN (2017) / ONS-NRS Census"),
        "quall4plus_sh_growth": ("Change in Level-4+ / degree share (2001-2011)", "BFN (2017) / ONS-NRS Census"),
        "ind2001_Agriculture_sh": ("Agriculture employment share (2001)", "BFN (2017) / ONS-NRS Census"),
        "ind2001_Mining_sh": ("Mining employment share (2001)", "BFN (2017) / ONS-NRS Census"),
        "ind2001_Manufacturing_sh": ("Manufacturing employment share (2001)", "BFN (2017) / ONS-NRS Census"),
        "ind2001_Construction_sh": ("Construction employment share (2001)", "BFN (2017) / ONS-NRS Census"),
        "ind2001_Retail_sh": ("Retail employment share (2001)", "BFN (2017) / ONS-NRS Census"),
        "ind2001_HotelRestaurant_sh": ("Hotel & restaurant employment share (2001)", "BFN (2017) / ONS-NRS Census"),
        "ind2001_Transport_sh": ("Transport employment share (2001)", "BFN (2017) / ONS-NRS Census"),
        "ind2001_Finance_sh": ("Finance employment share (2001)", "BFN (2017) / ONS-NRS Census"),
        "AgricultureShareGrowth": ("Change in agriculture employment share (2001-2011)", "BFN (2017) / ONS-NRS Census"),
        "MiningShareGrowth": ("Change in mining employment share (2001-2011)", "BFN (2017) / ONS-NRS Census"),
        "ManufacturingShareGrowth": ("Change in manufacturing employment share (2001-2011)", "BFN (2017) / ONS-NRS Census"),
        "ConstructionShareGrowth": ("Change in construction employment share (2001-2011)", "BFN (2017) / ONS-NRS Census"),
        "RetailShareGrowth": ("Change in retail employment share (2001-2011)", "BFN (2017) / ONS-NRS Census"),
        "HotelRestaurantShareGrowth": ("Change in hospitality employment share (2001-2011)", "BFN (2017) / ONS-NRS Census"),
        "TransportShareGrowth": ("Change in transport employment share (2001-2011)", "BFN (2017) / ONS-NRS Census"),
        "FinanceShareGrowth": ("Change in finance employment share (2001-2011)", "BFN (2017) / ONS-NRS Census"),
        "Ownedshare2001": ("Home ownership share: outright + mortgage (2001)", "BFN (2017) / ONS-NRS Census"),
        "CouncilRented2001": ("Council rented housing share (2001)", "BFN (2017) / ONS-NRS Census"),
        "CouncilRentedGrowth": ("Change in council rented share (2001-2011)", "BFN (2017) / ONS-NRS Census"),
        "PrivateRentedGrowth": ("Change in private rented share (2001-2011)", "BFN (2017) / ONS-NRS Census"),
        "OwnedshareGrowth": ("Change in home ownership share (2001-2011)", "BFN (2017) / ONS-NRS Census"),
        "PublicEmployment2014": ("Public sector employment share (2014)", "BFN (2017) / ONS APS"),
        "PublicEmploymentGrowth": ("Change in public sector employment share (2009-2014)", "BFN (2017) / ONS APS"),
        "MigrantEUAccessionGrowth": ("Change in EU accession migrant share (2001-2011)", "BFN (2017) / ONS-NRS Census"),
        "MigrantOldEUMemberGrowth": ("Change in EU-15 migrant share (2001-2011)", "BFN (2017) / ONS-NRS Census"),
        "MigrantElsewhereGrowth": ("Change in non-EU migrant share (2001-2011)", "BFN (2017) / ONS-NRS Census"),
        "InitialEUAccession": ("EU accession migrant resident share (2001)", "BFN (2017) / ONS-NRS Census"),
        "InitialOldEUMember": ("EU-15 migrant resident share (2001)", "BFN (2017) / ONS-NRS Census"),
        "InitialElsewhere": ("Non-EU migrant resident share (2001)", "BFN (2017) / ONS-NRS Census"),
        # Tier 1 Full GB (18 newly sourced)
        "pop_log_density_2016": ("Log population density: log(persons / km^2, Mid-2016)", "ONS Mid-2016 Pop. (MYE5)"),
        "pct_female_2016": ("Female resident population share (%, Mid-2016)", "ONS Mid-2016 Pop. (MYE2)"),
        "median_age_2016": ("Median resident age in years (Mid-2016)", "ONS Mid-2016 Pop. (MYE6)"),
        "birth_rate_per1000_2016": ("Live births per 1,000 residents (2015-16)", "ONS Mid-2016 Pop. (MYE3)"),
        "net_internal_mig_per1000_2016": ("Net internal UK migration per 1,000 residents (2015-16)", "ONS Mid-2016 Pop. (MYE3)"),
        "female_emp_rate_2016": ("Female employment rate aged 16-64 (%, Jul 2015-Jun 2016)", "ONS / NOMIS APS (NM_17_5)"),
        "pubs_per_sqkm_2016": ("Public houses & bars per km^2 (2016)", "ONS IDBR Pubs & Bars (2019)"),
        "pubs_per_10k_pop_2016": ("Public houses & bars per 10,000 residents (2016)", "ONS IDBR Pubs & Bars (2019)"),
        "pub_pct_change_2001_2016": ("Percentage change in total pubs & bars (2001-2016)", "ONS IDBR Pubs & Bars (2019)"),
        "small_pub_pct_change_2001_2016": ("Percentage change in small pubs (<10 staff, 2001-2016)", "ONS IDBR Pubs & Bars (2019)"),
        "house_price_jun2016": ("Average residential house price in GBP (June 2016)", "HM Land Registry UK HPI"),
        "house_price_growth_2006_2016": ("10-year house price growth (%, Jun 2006-Jun 2016)", "HM Land Registry UK HPI"),
        "gdp_2015_per_elector": ("Local GDP in GBP per registered elector (2015)", "ONS Regional GDP (2015)"),
        "gdp_growth_2010_2015": ("Cumulative local GDP growth rate (2010-2015)", "ONS Regional GDP (2010-15)"),
        "le_female_2013_15": ("Female life expectancy at birth in years (2013-15)", "ONS Life Expectancy (2013-15)"),
        "le_male_2013_15": ("Male life expectancy at birth in years (2013-15)", "ONS Life Expectancy (2013-15)"),
        "subs_2015_per_elector": ("Subsidies on products in GBP per elector (2015)", "ONS Regional Accounts (2015)"),
        "subs_growth_2010_2015": ("Cumulative subsidies-on-products growth (2010-2015)", "ONS Regional Accounts (2010-15)"),
        # Tier 2 England (37 newly sourced)
        "pct_private_school_2016": ("Independent / private school pupil share (%, Jan 2016)", "DfE Schools SFR 20/2016"),
        "pct_russell_group_2015": ("KS5 pupils progressing to Russell Group HEIs (%, 2014/15)", "DfE KS5 Destinations (LA13)"),
        "pct_top3rd_he_2015": ("KS5 pupils progressing to top-third HEIs (%, 2014/15)", "DfE KS5 Destinations (LA13)"),
        "pct_any_he_2015": ("KS5 pupils progressing to any higher education (%, 2014/15)", "DfE KS5 Destinations (LA13)"),
        "pct_white_british_2011": ("White British resident share (%, 2011 Census)", "ONS 2011 Census (KS201EW)"),
        "pct_asian_2011": ("Asian / Asian British resident share (%, 2011 Census)", "ONS 2011 Census (KS201EW)"),
        "pct_black_2011": ("Black / Black British resident share (%, 2011 Census)", "ONS 2011 Census (KS201EW)"),
        "avg_household_size_2011": ("Average household size in persons (2011 Census)", "ONS 2011 Census (QS406EW)"),
        "pct_one_person_hh_2011": ("One-person household share (%, 2011 Census)", "ONS 2011 Census (QS406EW)"),
        "pct_english_only_2011": ("English-only national identity share (%, 2011 Census)", "ONS 2011 Census (KS202EW)"),
        "pct_british_only_2011": ("British-only national identity share (%, 2011 Census)", "ONS 2011 Census (KS202EW)"),
        "pass_dual_uk_eu_sh": ("Dual UK + EU passport share (0-1, 2011 Census)", "ONS 2011 Census (Passports)"),
        "pass_dual_uk_ie_sh": ("Dual UK + Irish passport share (0-1, 2011 Census)", "ONS 2011 Census (Passports)"),
        "pass_dual_uk_row_sh": ("Dual UK + Rest-of-World passport share (0-1, 2011)", "ONS 2011 Census (Passports)"),
        "pass_eu_only_sh": ("Non-UK EU passport only share (0-1, 2011 Census)", "ONS 2011 Census (Passports)"),
        "pass_irish_sh": ("Irish passport only share (0-1, 2011 Census)", "ONS 2011 Census (Passports)"),
        "pass_none_sh": ("Share of residents holding no passport (0-1, 2011)", "ONS 2011 Census (Passports)"),
        "pass_row_only_sh": ("Rest-of-World passport only share (0-1, 2011 Census)", "ONS 2011 Census (Passports)"),
        "imd_income_average_score": ("IMD 2015 Income deprivation average score", "DCLG English IMD (2015)"),
        "imd_employment_average_score": ("IMD 2015 Employment deprivation average score", "DCLG English IMD (2015)"),
        "imd_education_average_score": ("IMD 2015 Education & skills deprivation average score", "DCLG English IMD (2015)"),
        "imd_health_average_score": ("IMD 2015 Health & disability deprivation average score", "DCLG English IMD (2015)"),
        "imd_crime_average_score": ("IMD 2015 Crime deprivation average score", "DCLG English IMD (2015)"),
        "imd_barriers_average_score": ("IMD 2015 Barriers to housing & services score", "DCLG English IMD (2015)"),
        "imd_living_average_score": ("IMD 2015 Living environment deprivation score", "DCLG English IMD (2015)"),
        "crime_violence_against_the_person_per1k_electors": ("Violence against the person offences per 1k electors", "Home Office Crime (pre-Jun 2016)"),
        "crime_sexual_offences_per1k_electors": ("Sexual offences per 1k electors", "Home Office Crime (pre-Jun 2016)"),
        "crime_robbery_per1k_electors": ("Robbery offences per 1k electors", "Home Office Crime (pre-Jun 2016)"),
        "crime_burglary_per1k_electors": ("Burglary offences per 1k electors", "Home Office Crime (pre-Jun 2016)"),
        "crime_vehicle_offences_per1k_electors": ("Vehicle offences per 1k electors", "Home Office Crime (pre-Jun 2016)"),
        "crime_criminal_damage_and_arson_per1k_electors": ("Criminal damage & arson offences per 1k electors", "Home Office Crime (pre-Jun 2016)"),
        "crime_drug_offences_per1k_electors": ("Drug offences per 1k electors", "Home Office Crime (pre-Jun 2016)"),
        "crime_public_order_offences_per1k_electors": ("Public order offences per 1k electors", "Home Office Crime (pre-Jun 2016)"),
        "married_pct_2011": ("Married adult resident share (%, 2011 Census)", "ONS 2011 Census (KS103EW)"),
        "christian_pct_2011": ("Christian resident share (%, 2011 Census)", "ONS 2011 Census (KS209EW)"),
        "no_religion_pct_2011": ("No-religion resident share (%, 2011 Census)", "ONS 2011 Census (KS209EW)"),
        "muslim_pct_2011": ("Muslim resident share (%, 2011 Census)", "ONS 2011 Census (KS209EW)"),
        # Level-2 Macro-Regions (23)
        "n_lads": ("Number of Local Authority Districts in region", "ONS / Electoral Commission"),
        "region_pop_2016": ("Regional total population (Mid-2016)", "ONS Mid-2016 Pop. Estimates"),
        "region_electorate_2016": ("Regional registered electorate (2016)", "UK Electoral Commission (2016)"),
        "region_pct_leave_2016": ("Regional aggregate Leave share (%; outcome summary)", "UK Electoral Commission (2016)"),
        "region_turnout_2016": ("Regional 2016 referendum turnout (%; excluded from X)", "UK Electoral Commission (2016)"),
        "con_share_ge2015": ("2015 General Election Conservative vote share (%)", "Electoral Commission / HoC Lib."),
        "lab_share_ge2015": ("2015 General Election Labour vote share (%)", "Electoral Commission / HoC Lib."),
        "ld_share_ge2015": ("2015 General Election Lib Dem vote share (%)", "Electoral Commission / HoC Lib."),
        "ukip_share_ge2015": ("2015 General Election UKIP vote share (%)", "Electoral Commission / HoC Lib."),
        "turnout_ge2015": ("2015 General Election regional turnout (%)", "Electoral Commission / HoC Lib."),
        "pct_exporters_to_eu_2015": ("Share of regional goods exporters trading with EU (%)", "HMRC Regional Trade (2015)"),
        "goods_exports_percap_2015": ("Regional goods exports in GBP per capita (2015)", "HMRC Regional Trade (2015)"),
        "spend_percap_total": ("Total identifiable public spending in GBP/capita (2014/15)", "HM Treasury PESA (2014/15)"),
        "spend_percap_health": ("Health public spending in GBP/capita (2014/15)", "HM Treasury PESA (2014/15)"),
        "spend_percap_education": ("Education public spending in GBP/capita (2014/15)", "HM Treasury PESA (2014/15)"),
        "spend_percap_social_protection": ("Social protection spending in GBP/capita (2014/15)", "HM Treasury PESA (2014/15)"),
        "spend_percap_economic_affairs": ("Economic affairs spending in GBP/capita (2014/15)", "HM Treasury PESA (2014/15)"),
        "spend_percap_housing_community": ("Housing & community spending in GBP/capita (2014/15)", "HM Treasury PESA (2014/15)"),
        "spend_percap_culture_recreation": ("Culture & recreation spending in GBP/capita (2014/15)", "HM Treasury PESA (2014/15)"),
        "spend_percap_public_order": ("Public order & safety spending in GBP/capita (2014/15)", "HM Treasury PESA (2014/15)"),
        "spend_percap_environment": ("Environment protection spending in GBP/capita (2014/15)", "HM Treasury PESA (2014/15)"),
        "spend_percap_defence": ("Defence identifiable spending in GBP/capita (2014/15)", "HM Treasury PESA (2014/15)"),
        "spend_percap_general_public": ("General public services spending in GBP/capita (2014/15)", "HM Treasury PESA (2014/15)"),
    }

    def classify_col(col):
        if col in id_target: return ("ID / Outcome", "Electoral Commission / BFN")
        if col in ck_t1_cols: return ("Tier 1 (Full GB)", "CK (ONS / NOMIS / Land Registry)")
        if col in sh_t1_cols: return ("Tier 1 (Full GB)", "SH (ONS GDP / Life Exp / Subsidies)")
        if col in ck_t2_cols: return ("Tier 2 (England)", "CK (NOMIS Census / DfE 2016)")
        if col in sh_t2_cols: return ("Tier 2 (England)", "SH (Passports / IMD 2015 / Crime)")
        if col in em_t2_cols: return ("Tier 2 (England)", "EM (Census Marriage & Religion)")
        if col.startswith("MEP_") or col == "EU75Leaveshare": return ("Baseline Political", "BFN (2017)")
        return ("Baseline Demo", "BFN (2017)")

    cb_rows = []
    for col in eng_complete.columns:
        tier, src = classify_col(col)
        desc, official_src = COL_META[col]
        in_gb = col in gb_complete.columns
        s = gb_complete[col] if in_gb else eng_complete[col]
        is_num = pd.api.types.is_numeric_dtype(s)
        cb_rows.append({
            "Column": col, "Tier": tier, "Source": src,
            "Official_Source": official_src, "Description": desc,
            "In_GB_378": in_gb, "In_Eng_324": True,
            "Min": round(float(s.min()), 4) if is_num else np.nan,
            "Median": round(float(s.median()), 4) if is_num else np.nan,
            "Max": round(float(s.max()), 4) if is_num else np.nan,
        })
    for col in regions_l2.columns:
        if col not in {"Region_Code", "Region"}:
            s = regions_l2[col]
            desc, official_src = COL_META[col]
            cb_rows.append({
                "Column": col, "Tier": "Level-2 (11 Regions)", "Source": "EM (UK Regions 2015 / Budgets)",
                "Official_Source": official_src, "Description": desc,
                "In_GB_378": False, "In_Eng_324": False,
                "Min": round(float(s.min()), 4), "Median": round(float(s.median()), 4), "Max": round(float(s.max()), 4),
            })
    cb_df = pd.DataFrame(cb_rows)
    cb_df.to_csv(PROC / "codebook_master.csv", index=False)

    # Check zero duplicate column names & strict full column rank (with intercept)
    assert len(gb_complete.columns) == len(set(gb_complete.columns))
    assert len(eng_complete.columns) == len(set(eng_complete.columns))

    for label, df_chk in [("master_gb_complete", gb_complete), ("master_england_complete", eng_complete)]:
        feat_cols = [c for c in df_chk.columns if c not in id_target]
        X = df_chk[feat_cols].to_numpy(dtype=float)
        Xs = (X - X.mean(0)) / X.std(0)
        Xa = np.column_stack([np.ones(len(Xs)), Xs])
        svals = np.linalg.svd(Xa, compute_uv=False)
        rank = int(np.sum(svals > 1e-6))
        assert rank == Xa.shape[1], f"{label} is rank-deficient: rank={rank} vs {Xa.shape[1]}"
        print(f"  [RANK OK] {label}: {len(feat_cols)} modeling features, full rank {rank}/{Xa.shape[1]} (min sv = {svals[-1]:.4f})")

    print("SUCCESS — ALL UNIFIED MASTER DATASETS BUILT WITH ZERO NaNs, ZERO DUPLICATES & FULL RANK:")
    print(f"  1. master_gb_complete.csv      : {gb_complete.shape[0]} rows x {gb_complete.shape[1]} cols (NaNs = 0, {len(gb_complete.columns)-len(id_target)} modeling features)")
    print(f"  2. master_england_complete.csv : {eng_complete.shape[0]} rows x {eng_complete.shape[1]} cols (NaNs = 0, {len(eng_complete.columns)-len(id_target)} modeling features)")
    print(f"  3. master_regions_level2.csv   : {regions_l2.shape[0]} rows x {regions_l2.shape[1]} cols (NaNs = 0)")
    print(f"  4. master_subsamples_extra.csv : {subsamples.shape[0]} rows x {subsamples.shape[1]} cols (optional partial vars)")
    print(f"  5. codebook_master.csv         : {len(cb_df)} documented variables")
    print("\nBreakdown of modeling columns by Tier & Source:")
    print(cb_df.groupby(["Tier", "Source"]).size().to_string())


if __name__ == "__main__":
    main()

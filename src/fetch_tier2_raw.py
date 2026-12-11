"""
fetch_tier2_raw.py
------------------
Downloads clean pre-Brexit (<= June 2016) Tier 2 datasets into ``data/raw/tier2/``
plus the Full-GB UK House Price Index (Tier 1) into ``data/raw/``:

1. [Tier 1, Full GB] HM Land Registry UK House Price Index -> ``data/raw/ukhpi_average_prices_uk.csv``
2. [Tier 2, E&W]     ONS Drug-Misuse Deaths by Local Authority -> ``data/raw/tier2/ons_drug_misuse_deaths_la_ew.xlsx``
3. [Tier 2, E&W]     NOMIS 2011 Census National Identity (KS202EW) -> ``data/raw/tier2/nomis_census2011_national_identity_ew.csv``
4. [Tier 2, England] DfE Jan 2016 Independent Schools & 2014/15 KS5 Russell Group Destinations ->
                     ``data/raw/tier2/dfe_schools_pupils_jan2016_la_eng.xlsx`` &
                     ``data/raw/tier2/dfe_ks5_russell_group_2014_15_la_eng.xlsx``
5. [Tier 2, E&W]     NOMIS 2011 Census Passports Held (KS205EW) -> ``data/raw/tier2/nomis_census2011_passports_ew.csv``

Note:
    Pre-Brexit recorded crime, IMD 2015, and dual-passport shares are sourced
    from teammate SH's ``data/preprocessed_SH/`` pipeline; all files are merged
    downstream by ``src/build_master_datasets.py``.
"""

import json
import re
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
TIER2 = RAW / "tier2"
TIER2.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; stat-inference-project/1.0)"}


def fetch_bytes(url: str, timeout: int = 60) -> bytes:
    """Send an HTTP GET request and return the raw response bytes.

    Args:
        url: Full HTTP(S) URL to fetch.
        timeout: Request timeout in seconds.

    Returns:
        Raw response body as bytes.
    """
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def fetch_json(url: str, timeout: int = 60) -> dict:
    """Fetch a UTF-8 JSON endpoint and parse it into a Python dictionary.

    Args:
        url: Full URL of the JSON API endpoint (e.g., NOMIS SDMX metadata).
        timeout: Request timeout in seconds.

    Returns:
        Parsed JSON payload as a dictionary.
    """
    return json.loads(fetch_bytes(url, timeout=timeout).decode("utf-8"))


def download_file(url: str, dest: Path) -> Path:
    """Download a remote file to ``dest`` and log its repo-relative path and size.

    Args:
        url: Direct download URL.
        dest: Local destination path (overwritten if it already exists).

    Returns:
        Path to the saved file.
    """
    data = fetch_bytes(url, timeout=120)
    dest.write_bytes(data)
    print(f"  [OK] Saved {dest.relative_to(ROOT)} ({len(data)/1024:.1f} KB) <- {url}")
    return dest


def fetch_ukhpi() -> None:
    """Scrape GOV.UK for the HM Land Registry UK House Price Index Average Prices CSV.

    Locates the latest UK HPI downloads page, selects the non-seasonally-adjusted
    overall Average Prices CSV (covering England, Wales & Scotland from 1995 onward),
    and saves it to ``data/raw/ukhpi_average_prices_uk.csv``.
    """
    print("\n1. [Tier 1, Full GB] Fetching UK House Price Index Average Prices CSV...")
    col_url = "https://www.gov.uk/government/collections/uk-house-price-index-reports"
    html = fetch_bytes(col_url).decode("utf-8", errors="ignore")
    ds_links = re.findall(r'href="(/government/statistical-data-sets/uk-house-price-index-data-downloads[^"]*)"', html)
    if not ds_links:
        print("  [WARN] No UK HPI downloads page link found.")
        return
    ds_url = "https://www.gov.uk" + ds_links[0]
    ds_html = fetch_bytes(ds_url).decode("utf-8", errors="ignore")
    csv_links = re.findall(r'href="(https?://[^"]+\.csv)"', ds_html, flags=re.I)
    chosen = None
    for link in csv_links:
        if "average-prices" in link.lower() and "property-type" not in link.lower() and "sa" not in link.lower():
            chosen = link
            break
    if not chosen:
        for link in csv_links:
            if "average" in link.lower():
                chosen = link
                break
    if not chosen:
        print(f"  [WARN] Could not find Average-prices CSV among {len(csv_links)} CSV links on {ds_url}")
        return
    download_file(chosen, RAW / "ukhpi_average_prices_uk.csv")


def fetch_ons_drug_deaths() -> None:
    """Scrape the ONS Drug Misuse Deaths by Local Authority page and download the workbook.

    Prefers an edition containing pre-2019 boundary tables covering 2013–2015 /
    2014–2016 rates, saving to ``data/raw/tier2/ons_drug_misuse_deaths_la_ew.<ext>``.
    Used as a Tier-3 partial subsample variable in ``master_subsamples_extra.csv``.
    """
    print("\n2. [Tier 2/3, E&W] Fetching ONS Drug Misuse Deaths by Local Authority...")
    base = (
        "https://www.ons.gov.uk/peoplepopulationandcommunity/birthsdeathsandmarriages/deaths/"
        "datasets/drugmisusedeathsbylocalauthority"
    )
    html = fetch_bytes(base).decode("utf-8", errors="ignore")
    links = re.findall(r'href="(/file\?uri=[^"]+\.(?:xlsx?|xls))"', html, flags=re.I)
    chosen = None
    for link in links:
        if any(tag in link.lower() for tag in ("2016", "2017", "2018")):
            chosen = link
            break
    if not chosen and links:
        chosen = links[-1]
    if chosen:
        ext = Path(chosen.split("=")[-1]).suffix or ".xlsx"
        download_file("https://www.ons.gov.uk" + chosen, TIER2 / f"ons_drug_misuse_deaths_la_ew{ext}")
    else:
        print("  [WARN] No drug deaths file link found.")


def fetch_nomis_national_identity() -> None:
    """Download 2011 Census National Identity (``KS202EW`` / ``NM_609_1``) from NOMIS.

    Filters to ``geography=TYPE464`` (all 348 England & Wales 2016 LADs),
    ``rural_urban=0`` (Total), and ``measures=20301`` (Percent only) to stay well
    below NOMIS's 25,000-row API limit.

    Saves:
        ``data/raw/tier2/nomis_census2011_national_identity_ew.csv``.
    """
    print("\n3. [Tier 2, E&W] Fetching NOMIS 2011 Census National Identity (KS202EW, Percent only)...")
    url = (
        "https://www.nomisweb.co.uk/api/v01/dataset/NM_609_1.data.csv"
        "?geography=TYPE464&rural_urban=0&measures=20301"
        "&select=geography_code,geography_name,cell_name,measures_name,obs_value"
    )
    download_file(url, TIER2 / "nomis_census2011_national_identity_ew.csv")


def fetch_dfe_education_2016() -> None:
    """Download DfE England Upper-Tier LA school & higher-education destination tables.

    Fetches two pre-referendum Department for Education workbooks (mapped from
    152 Upper-Tier LAs to 324 English LADs inside ``src/build_master_datasets.py``):
      - Jan 2016 Independent / Private school pupil share (``SFR20/2016``) ->
        ``data/raw/tier2/dfe_schools_pupils_jan2016_la_eng.xlsx``
      - 2014/15 KS5 Destinations (Russell Group, Top-Third HE, Any HE) ->
        ``data/raw/tier2/dfe_ks5_russell_group_2014_15_la_eng.xlsx``
    """
    print("\n4. [Tier 2, England] Fetching DfE 2015-2016 Private Schools & Russell Group Destinations...")
    # A) Independent / private schools (Jan 2016, SFR 20/2016)
    priv_url = "https://www.gov.uk/government/uploads/system/uploads/attachment_data/file/533028/SFR20_2016_LA_Tables_2016.xlsx"
    try:
        download_file(priv_url, TIER2 / "dfe_schools_pupils_jan2016_la_eng.xlsx")
    except Exception as e:
        print(f"  [WARN] Direct Jan 2016 schools URL failed ({e}); scraping release page...")
        rel_html = fetch_bytes(
            "https://www.gov.uk/government/statistics/schools-pupils-and-their-characteristics-january-2016"
        ).decode("utf-8", errors="ignore")
        links = re.findall(r'href="(https?://[^"]+(?:LA_Tables|la_tables)[^"]+\.(?:xlsx?|csv))"', rel_html, flags=re.I)
        if links:
            download_file(links[0], TIER2 / "dfe_schools_pupils_jan2016_la_eng.xlsx")

    # B) KS5 Russell Group / HE progression (2014/15 cohort, published 2016)
    for slug in ("destinations-of-ks4-and-ks5-pupils-2015-revised", "destinations-of-ks4-and-ks5-pupils-2016"):
        page_url = f"https://www.gov.uk/government/statistics/{slug}"
        try:
            html = fetch_bytes(page_url).decode("utf-8", errors="ignore")
            links = re.findall(r'href="(https?://[^"]+\.(?:xlsx?|xls))"', html, flags=re.I)
            ks5_links = [
                link for link in links
                if "ks5" in link.lower() and any(k in link.lower() for k in ("la", "local", "main"))
            ]
            if not ks5_links:
                ks5_links = [link for link in links if "ks5" in link.lower()]
            if ks5_links:
                ext = Path(ks5_links[0].split("?")[0]).suffix or ".xlsx"
                download_file(ks5_links[0], TIER2 / f"dfe_ks5_russell_group_2014_15_la_eng{ext}")
                return
        except Exception as e:
            print(f"  [WARN] {slug} failed: {e}")


def fetch_nomis_passports_ew() -> None:
    """Look up and download 2011 Census Passports Held (``KS205EW``) from NOMIS.

    Saves percent-only values (``measures=20301``) for all 348 England & Wales
    2016 LADs (``geography=TYPE464``, ``rural_urban=0``) to
    ``data/raw/tier2/nomis_census2011_passports_ew.csv``.
    *(Note: ``build_master_datasets.py`` uses SH's richer ``passport.csv`` which
    adds Dual UK-EU/UK-IE/UK-RoW breakdowns; this raw file is kept for provenance.)*
    """
    print("\n5. [Tier 2, E&W] Fetching NOMIS 2011 Census Passports Held (KS205EW, Percent only)...")
    j = fetch_json("https://www.nomisweb.co.uk/api/v01/dataset/def.sdmx.json?search=*KS205EW*")
    kf = j.get("structure", {}).get("keyfamilies", {}).get("keyfamily", [])
    if not kf:
        print("  [WARN] KS205EW not found on NOMIS.")
        return
    ds_id = kf[0]["id"]
    print(f"  Found KS205EW -> {ds_id}: {kf[0]['name']['value']}")
    url = (
        f"https://www.nomisweb.co.uk/api/v01/dataset/{ds_id}.data.csv"
        f"?geography=TYPE464&rural_urban=0&measures=20301"
        f"&select=geography_code,geography_name,cell_name,measures_name,obs_value"
    )
    download_file(url, TIER2 / "nomis_census2011_passports_ew.csv")


def main() -> None:
    """Run all Tier 2 (plus UK HPI) raw dataset fetchers, logging errors without aborting."""
    for fn in (
        fetch_ukhpi,
        fetch_ons_drug_deaths,
        fetch_nomis_national_identity,
        fetch_dfe_education_2016,
        fetch_nomis_passports_ew,
    ):
        try:
            fn()
        except Exception as e:
            print(f"  [ERROR] {fn.__name__} failed: {e}")


if __name__ == "__main__":
    main()

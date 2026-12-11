"""
fetch_tier1_raw.py
------------------
Downloads official UK Local Authority datasets (ONS & NOMIS open APIs) directly
into ``data/raw/`` without requiring any API keys:

1. ONS Public Houses & Bars by UK Local Authority (2001–2019) -> ``ons_pubs_bars_la_2001_2019.xls``
2. ONS Mid-2016 UK Population Estimates (Sex, Area, Density, Births, Migration) -> ``ons_uk_mid2016_population.xls``
3. NOMIS APS Female Employment Rate (Jul 2015–Jun 2016, GB LADs) -> ``nomis_aps_female_employment_2016.csv``
4. NOMIS 2011 Census Ethnicity (KS201EW) & Household Size (QS406EW, E&W LADs) ->
   ``nomis_census2011_ethnicity_ew.csv`` and ``nomis_census2011_household_size_ew.csv``

Note:
    UK House Price Index (``ukhpi_average_prices_uk.csv``) is sourced separately
    from HM Land Registry open data. All downloaded files are consumed downstream
    by ``src/build_master_datasets.py``.
"""

import json
import re
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; stat-inference-project/1.0)"}


def fetch_bytes(url: str, timeout: int = 45) -> bytes:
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


def fetch_json(url: str, timeout: int = 45) -> dict:
    """Fetch a UTF-8 JSON endpoint and parse it into a Python dictionary.

    Args:
        url: Full URL of the JSON API endpoint (e.g., NOMIS SDMX metadata).
        timeout: Request timeout in seconds.

    Returns:
        Parsed JSON payload as a dictionary.
    """
    return json.loads(fetch_bytes(url, timeout=timeout).decode("utf-8"))


def download_file(url: str, dest: Path) -> Path:
    """Download a remote file to ``dest`` and print its saved size.

    Args:
        url: Direct download URL.
        dest: Local destination path (overwritten if it already exists).

    Returns:
        Path to the saved file.
    """
    data = fetch_bytes(url, timeout=90)
    dest.write_bytes(data)
    print(f"  [OK] Saved {dest.name} ({len(data)/1024:.1f} KB) <- {url}")
    return dest


def fetch_ons_pubs() -> None:
    """Scrape the ONS Pubs & Bars dataset page and download the 2001–2019 spreadsheet.

    Saves:
        ``data/raw/ons_pubs_bars_la_2001_2019.<ext>`` (typically ``.xls``).
    """
    print("\n1. Fetching ONS Pubs & Bars by UK Local Authority (2001-2019)...")
    page_url = (
        "https://www.ons.gov.uk/businessindustryandtrade/business/"
        "activitysizeandlocation/datasets/publichousesandbarsbysizelocalauthoritiesoftheuk2001to2019"
    )
    html = fetch_bytes(page_url).decode("utf-8", errors="ignore")
    links = re.findall(r'href="(/file\?uri=[^"]+\.(?:xlsx?|csv|zip))"', html, flags=re.I)
    if not links:
        print("  [WARN] No direct file links found on ONS pubs page.")
        return
    file_url = "https://www.ons.gov.uk" + links[0]
    ext = Path(urllib.parse.urlparse(file_url).query.split("=")[-1]).suffix or ".xls"
    download_file(file_url, RAW / f"ons_pubs_bars_la_2001_2019{ext}")


def fetch_ons_mid2016_pop() -> None:
    """Scrape the ONS UK Population Estimates page and download the Mid-2016 workbook.

    Checks the main dataset page first for links containing ``2016`` or ``mye16``,
    falling back to the ``/mid2016`` edition page if needed.

    Saves:
        ``data/raw/ons_uk_mid2016_population.<ext>`` (typically ``.xls``).
    """
    print("\n2. Fetching ONS Mid-2016 UK Population Estimates...")
    page_url = (
        "https://www.ons.gov.uk/peoplepopulationandcommunity/populationandmigration/"
        "populationestimates/datasets/populationestimatesforukenglandandwalesscotlandandnorthernireland"
    )
    html = fetch_bytes(page_url).decode("utf-8", errors="ignore")
    links = re.findall(r'href="(/file\?uri=[^"]*(?:2016|mye16)[^"]*\.(?:xlsx?|zip))"', html, flags=re.I)
    if not links:
        ed_url = page_url + "/mid2016"
        html = fetch_bytes(ed_url).decode("utf-8", errors="ignore")
        links = re.findall(r'href="(/file\?uri=[^"]+\.(?:xlsx?|zip))"', html, flags=re.I)
    if not links:
        print("  [WARN] No direct mid-2016 population link found.")
        return
    chosen = links[0]
    for link in links:
        if "ukmidyearestimates2016" in link.lower() or "mye16" in link.lower():
            chosen = link
            break
    file_url = "https://www.ons.gov.uk" + chosen
    ext = Path(chosen.split("=")[-1]).suffix or ".zip"
    download_file(file_url, RAW / f"ons_uk_mid2016_population{ext}")


def nomis_find_dataset(search_term: str) -> list[tuple[str, str]]:
    """Search the NOMIS SDMX metadata API for datasets matching ``search_term``.

    Args:
        search_term: Substring or Census table code to search (e.g., ``"KS201EW"``).

    Returns:
        List of ``(dataset_id, dataset_title)`` pairs returned by NOMIS.
    """
    q = urllib.parse.quote(search_term)
    url = f"https://www.nomisweb.co.uk/api/v01/dataset/def.sdmx.json?search=*{q}*"
    j = fetch_json(url)
    kf = j.get("structure", {}).get("keyfamilies", {}).get("keyfamily", [])
    return [(item["id"], item["name"]["value"]) for item in kf]


def nomis_get_codelist(dataset_id: str, dim: str) -> list[tuple[str, str]]:
    """Retrieve valid code/label pairs for a single dimension of a NOMIS dataset.

    Args:
        dataset_id: NOMIS dataset identifier (e.g., ``"NM_17_5"``).
        dim: Dimension name to inspect (e.g., ``"variable"``, ``"time"``).

    Returns:
        List of ``(code_value, human_readable_description)`` tuples.
    """
    url = f"https://www.nomisweb.co.uk/api/v01/dataset/{dataset_id}/{dim}.def.sdmx.json"
    j = fetch_json(url)
    codes = j["structure"]["codelists"]["codelist"][0]["code"]
    return [(c["value"], c["description"]["value"]) for c in codes]


def fetch_nomis_aps_female_emp() -> None:
    """Query NOMIS APS (``NM_17_5``) for the 16–64 female employment rate up to Jun 2016.

    Looks up the exact variable code for female 16–64 employment rate and the
    pre-referendum time period (preferring ``Jun 2016``), then downloads all
    2015–2019 GB Local Authority Districts (``geography=TYPE464`` = exact 2016 LAD codes).

    Saves:
        ``data/raw/nomis_aps_female_employment_2016.csv``.
    """
    print("\n3. Fetching NOMIS APS Female Employment Rate (2015-2016, GB Local Authorities)...")
    ds = "NM_17_5"
    vars_list = nomis_get_codelist(ds, "variable")
    fem_var = None
    for code, desc in vars_list:
        if "employment rate" in desc.lower() and "female" in desc.lower() and "16-64" in desc.lower():
            fem_var = (code, desc)
            break

    times = nomis_get_codelist(ds, "time")
    t_2016 = None
    for code, desc in times:
        if "jun 2016" in desc.lower() or "mar 2016" in desc.lower() or "dec 2015" in desc.lower():
            t_2016 = (code, desc)
            if "jun 2016" in desc.lower():
                break

    print(f"  Matched APS variable={fem_var}, time={t_2016}")
    if not fem_var or not t_2016:
        print("  [WARN] Could not match APS variable/time.")
        return

    url = (
        f"https://www.nomisweb.co.uk/api/v01/dataset/{ds}.data.csv"
        f"?geography=TYPE464&date={t_2016[0]}&variable={fem_var[0]}&measures=20599,21001"
        f"&select=geography_code,geography_name,date_name,variable_name,measures_name,obs_value"
    )
    download_file(url, RAW / "nomis_aps_female_employment_2016.csv")


def fetch_nomis_census_2011() -> None:
    """Download 2011 Census Ethnicity (``KS201EW``) and Household Size (``QS406EW``) from NOMIS.

    Filters to ``geography=TYPE464`` (2016 LADs) and ``rural_urban=0`` (Total, avoiding
    NOMIS's 25,000-row API truncation) with counts (``20100``) and percentages (``20301``).
    Note that these two tables cover England & Wales only (348 LADs) and are routed to
    Tier 2 inside ``src/build_master_datasets.py``.

    Saves:
        - ``data/raw/nomis_census2011_ethnicity_ew.csv``
        - ``data/raw/nomis_census2011_household_size_ew.csv``
    """
    print("\n4. Fetching NOMIS 2011 Census Ethnicity (KS201EW) & Household Size (QS406EW)...")
    tables = [
        ("KS201EW", "nomis_census2011_ethnicity_ew.csv"),
        ("QS406EW", "nomis_census2011_household_size_ew.csv"),
    ]
    for code_name, out_name in tables:
        matches = nomis_find_dataset(code_name)
        if not matches:
            print(f"  [WARN] Could not find NOMIS dataset for {code_name}")
            continue
        ds_id, ds_title = matches[0]
        print(f"  Found {code_name} -> {ds_id}: {ds_title}")
        url = (
            f"https://www.nomisweb.co.uk/api/v01/dataset/{ds_id}.data.csv"
            f"?geography=TYPE464&rural_urban=0&measures=20100,20301"
            f"&select=geography_code,geography_name,cell_name,measures_name,obs_value"
        )
        try:
            download_file(url, RAW / out_name)
        except Exception as e:
            print(f"  Retrying {code_name} without column filter ({e})...")
            url_full = (
                f"https://www.nomisweb.co.uk/api/v01/dataset/{ds_id}.data.csv"
                f"?geography=TYPE464&rural_urban=0&measures=20100,20301"
            )
            download_file(url_full, RAW / out_name)


def main() -> None:
    """Run all Tier 1 / NOMIS raw dataset fetchers, logging any errors without aborting."""
    for fn in (fetch_ons_pubs, fetch_ons_mid2016_pop, fetch_nomis_aps_female_emp, fetch_nomis_census_2011):
        try:
            fn()
        except Exception as e:
            print(f"  [ERROR] {fn.__name__} failed: {e}")


if __name__ == "__main__":
    main()

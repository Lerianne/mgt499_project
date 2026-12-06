"""Download supplementary Eurostat data and build a workbook of project tables."""

from __future__ import annotations

from datetime import date
from itertools import product
from math import prod
from pathlib import Path
import re

import pandas as pd
import requests


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
EUROSTAT_API = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/env_waspac"
EUROSTAT_PRODUCT = "https://ec.europa.eu/eurostat/databrowser/product/page/ENV_WASPAC"
MUNICIPAL_API = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/env_wasmun"
MUNICIPAL_PRODUCT = "https://ec.europa.eu/eurostat/databrowser/view/env_wasmun/default/table?lang=en"
SUPD_REPORT = (
    "https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/"
    "?uri=CELEX:52026DC0160"
)
SUPD_PDF = (
    "https://ec.europa.eu/transparency/documents-register/api/files/"
    "COM(2026)160_0/090166e52c3494f3"
)

MATERIAL_CODES = {
    "plastic": "W150102",
    "metal": "W150104",
    "glass": "W150107",
}
OPERATIONS = {
    "generated": "GEN",
    "recycled": "RCY",
}
COUNTRY_NAMES = {
    "AT": "Austria",
    "BE": "Belgium",
    "BG": "Bulgaria",
    "CY": "Cyprus",
    "CZ": "Czechia",
    "DE": "Germany",
    "DK": "Denmark",
    "EE": "Estonia",
    "EL": "Greece",
    "ES": "Spain",
    "FI": "Finland",
    "FR": "France",
    "HR": "Croatia",
    "HU": "Hungary",
    "IE": "Ireland",
    "IS": "Iceland",
    "IT": "Italy",
    "LI": "Liechtenstein",
    "LT": "Lithuania",
    "LU": "Luxembourg",
    "LV": "Latvia",
    "MT": "Malta",
    "NL": "Netherlands",
    "NO": "Norway",
    "PL": "Poland",
    "PT": "Portugal",
    "RO": "Romania",
    "SE": "Sweden",
    "SI": "Slovenia",
    "SK": "Slovakia",
}

# Transcribed from Annex 3 of the Commission's first SUP Directive report.
# These are separate-collection rates for single-use plastic beverage bottles,
# not DRS return rates; the report notes heterogeneous reporting methods.
SUPD_2022_ROWS = [
    ("Estonia", "EE", 100.66, "DRS", "DRS in place"),
    ("Poland", "PL", 100.00, "No", "DRS in 2025"),
    ("Finland", "FI", 98.83, "DRS", "DRS in place"),
    ("Germany", "DE", 97.11, "DRS", "DRS in place"),
    ("Denmark", "DK", 91.94, "Not specified", "DRS in place"),
    ("Sweden", "SE", 90.33, "DRS", "DRS in place"),
    ("Norway", "NO", 89.74, "DRS", "DRS in place"),
    ("Lithuania", "LT", 86.94, "Not specified", "DRS in place"),
    ("Croatia", "HR", 86.62, "Not specified", "DRS in place"),
    ("Iceland", "IS", 84.31, "DRS", "DRS in place"),
    ("Slovakia", "SK", 78.98, "DRS", "DRS in place"),
    ("Belgium", "BE", 78.21, "No (EPR)", "No"),
    ("Austria", "AT", 75.98, "Not specified", "DRS to be established in 2025"),
    ("Czechia", "CZ", 74.20, "No (EPR)", "DRS to be established in 2026"),
    ("Netherlands", "NL", 67.73, "DRS", "DRS in place"),
    ("Italy", "IT", 67.03, "No (EPR)", "No"),
    ("Luxembourg", "LU", 61.63, "Not specified", "No"),
    ("Romania", "RO", 60.07, "No data", "No"),
    ("Latvia", "LV", 56.84, "No (EPR)", "DRS expanded in 2023"),
    ("France", "FR", 53.28, "No (EPR)", "DRS under discussion"),
    ("Ireland", "IE", 48.66, "No DRS", "DRS established in 2024"),
    ("Cyprus", "CY", 45.62, "No (EPR)", "DRS being set up"),
    ("Portugal", "PT", 43.12, "Not specified", "DRS established in 2024"),
    ("Spain", "ES", 39.52, "No", "No"),
    ("Greece", "EL", 38.68, "No DRS", "DRS planned but postponed to 2025"),
    ("Bulgaria", "BG", 38.21, "Not specified", "No"),
    ("Malta", "MT", 24.96, "No DRS", "DRS planned"),
    ("Hungary", "HU", 19.17, "No", "DRS started 2024"),
]


def _reverse_index(dimension: dict) -> dict[int, str]:
    index = dimension["category"]["index"]
    if isinstance(index, list):
        return {position: code for position, code in enumerate(index)}
    return {position: code for code, position in index.items()}


def _read_geo_time_series(payload: dict, value_column: str) -> pd.DataFrame:
    dimension_ids = payload["id"]
    sizes = payload["size"]
    strides = [prod(sizes[index + 1 :]) for index in range(len(sizes))]
    geo_positions = _reverse_index(payload["dimension"]["geo"])
    time_positions = _reverse_index(payload["dimension"]["time"])
    geo_dimension = dimension_ids.index("geo")
    time_dimension = dimension_ids.index("time")
    statuses = payload.get("status", {})
    records = []
    for flat_index, value in payload.get("value", {}).items():
        position = int(flat_index)
        geo_position = (position // strides[geo_dimension]) % sizes[geo_dimension]
        time_position = (position // strides[time_dimension]) % sizes[time_dimension]
        geo = geo_positions[geo_position]
        year = int(time_positions[time_position])
        if geo not in COUNTRY_NAMES:
            continue
        if isinstance(statuses, dict):
            status = statuses.get(str(flat_index), "")
        elif isinstance(statuses, list) and position < len(statuses):
            status = statuses[position] or ""
        else:
            status = ""
        records.append(
            {
                "geo": geo,
                "country": COUNTRY_NAMES[geo],
                "year": year,
                value_column: value,
                f"{value_column}_status": status,
            }
        )
    return pd.DataFrame(records)


def _download_series(material: str, operation: str) -> pd.DataFrame:
    params = {
        "lang": "en",
        "freq": "A",
        "waste": MATERIAL_CODES[material],
        "wst_oper": OPERATIONS[operation],
        "unit": "KG_HAB",
    }
    response = requests.get(EUROSTAT_API, params=params, timeout=60)
    response.raise_for_status()
    payload = response.json()

    series = _read_geo_time_series(
        payload,
        value_column=f"{operation}_kg_per_capita",
    )
    series = series.rename(
        columns={
            f"{operation}_kg_per_capita_status": f"{operation}_status",
        }
    )
    series["material"] = material
    series["waste_code"] = MATERIAL_CODES[material]
    series["operation_code"] = OPERATIONS[operation]
    series["unit"] = "kg per capita"
    return series


def collect_eurostat_quantities() -> pd.DataFrame:
    """Fetch material-specific generated and recycled packaging kg per capita."""
    project_geos = set()
    project_years = set()
    project_countries = {}
    for material in MATERIAL_CODES:
        panel = pd.read_csv(
            DATA_DIR / f"drs_recycling_panel_{material}_2024.csv",
            usecols=["geo", "country", "year"],
        )
        project_geos.update(panel["geo"].unique())
        project_years.update(panel["year"].unique())
        project_countries.update(
            panel[["geo", "country"]].drop_duplicates().set_index("geo")["country"].to_dict()
        )

    all_series = []
    for material, operation in product(MATERIAL_CODES, OPERATIONS):
        series = _download_series(material, operation)
        series = series[
            series["geo"].isin(project_geos)
            & series["year"].between(min(project_years), max(project_years))
        ]
        all_series.append(series)

    stacked = pd.concat(all_series, ignore_index=True)
    keys = ["geo", "country", "year", "material"]
    values = [
        "generated_kg_per_capita",
        "generated_status",
        "recycled_kg_per_capita",
        "recycled_status",
    ]
    quantities = (
        stacked.groupby(keys, as_index=False, sort=False)[values]
        .first()
    )

    skeleton = pd.concat(
        [
            pd.read_csv(
                DATA_DIR / f"drs_recycling_panel_{material}_2024.csv",
                usecols=["geo", "year"],
            ).assign(material=material)
            for material in MATERIAL_CODES
        ],
        ignore_index=True,
    )
    skeleton = skeleton.drop_duplicates(["geo", "year", "material"])
    quantities = skeleton.merge(
        quantities,
        on=["geo", "year", "material"],
        how="left",
        validate="one_to_one",
    )
    quantities["country"] = quantities["geo"].map(project_countries)
    quantities["source"] = "Eurostat env_waspac"
    quantities["source_url"] = EUROSTAT_PRODUCT
    quantities["downloaded_on"] = date.today().isoformat()
    quantities = quantities.sort_values(["material", "geo", "year"]).reset_index(drop=True)
    if quantities.duplicated(["geo", "year", "material"]).any():
        raise ValueError("Eurostat quantity table contains duplicate country-year-material rows")
    return quantities


def collect_municipal_waste() -> pd.DataFrame:
    """Fetch municipal waste generated and recycled as contextual indicators."""
    project_panel = pd.read_csv(
        DATA_DIR / "drs_recycling_panel_plastic_2024.csv",
        usecols=["geo", "country", "year"],
    ).drop_duplicates(["geo", "year"])
    series = []
    for operation, column in (
        ("GEN", "municipal_generated_kg_per_capita"),
        ("RCY", "municipal_recycled_kg_per_capita"),
    ):
        response = requests.get(
            MUNICIPAL_API,
            params={
                "lang": "en",
                "freq": "A",
                "wst_oper": operation,
                "unit": "KG_HAB",
            },
            timeout=60,
        )
        response.raise_for_status()
        frame = _read_geo_time_series(response.json(), column)
        frame = frame.loc[
            frame["geo"].isin(project_panel["geo"])
            & frame["year"].between(project_panel["year"].min(), project_panel["year"].max())
        ]
        series.append(frame)

    municipal = project_panel.merge(
        series[0][["geo", "year", "municipal_generated_kg_per_capita", "municipal_generated_kg_per_capita_status"]],
        on=["geo", "year"],
        how="left",
        validate="one_to_one",
    ).merge(
        series[1][["geo", "year", "municipal_recycled_kg_per_capita", "municipal_recycled_kg_per_capita_status"]],
        on=["geo", "year"],
        how="left",
        validate="one_to_one",
    )
    municipal["source"] = "Eurostat env_wasmun"
    municipal["source_url"] = MUNICIPAL_PRODUCT
    municipal["downloaded_on"] = date.today().isoformat()
    return municipal.sort_values(["geo", "year"]).reset_index(drop=True)


def create_supd_2022() -> pd.DataFrame:
    data = pd.DataFrame(
        SUPD_2022_ROWS,
        columns=[
            "country",
            "geo",
            "separate_collection_rate_pct",
            "use_of_drs_data_as_reported",
            "drs_status_in_eea_reference",
        ],
    )
    plastic_panel = pd.read_csv(
        DATA_DIR / "drs_recycling_panel_plastic_2024.csv",
        usecols=["geo", "year", "has_drs"],
    )
    drs_2022 = plastic_panel.loc[plastic_panel["year"].eq(2022), ["geo", "has_drs"]]
    data = data.merge(drs_2022, on="geo", how="left", validate="one_to_one")
    data = data.rename(columns={"has_drs": "plastic_drs_active_in_2022"})
    data["reference_year"] = 2022
    data["rate_outside_0_100"] = ~data["separate_collection_rate_pct"].between(0, 100)
    data["measure_note"] = (
        "Separate collection rate for single-use plastic beverage bottles; "
        "not a DRS return rate or a multi-year causal outcome."
    )
    data["drs_status_source_reference"] = "EEA 2025 for EU countries; EEA 2024 for EEA-EFTA countries"
    data["source"] = "European Commission, COM(2026)160, Annex 3"
    data["source_url"] = SUPD_REPORT
    data["source_pdf_url"] = SUPD_PDF
    return data.sort_values("separate_collection_rate_pct", ascending=False).reset_index(drop=True)


def _safe_sheet_name(name: str, used: set[str]) -> str:
    base = re.sub(r"[\[\]:*?/\\]", "_", name).strip("'") or "Table"
    base = base[:31]
    candidate = base
    suffix = 1
    while candidate.casefold() in used:
        suffix_text = f"_{suffix}"
        candidate = f"{base[: 31 - len(suffix_text)]}{suffix_text}"
        suffix += 1
    used.add(candidate.casefold())
    return candidate


def build_workbook() -> Path:
    """Combine every project CSV and original deposit workbook table."""
    output = DATA_DIR / "project_data_catalog.xlsx"
    tables: list[tuple[str, str, pd.DataFrame]] = []

    for path in sorted(DATA_DIR.rglob("*.csv")):
        if path.name.startswith("~$"):
            continue
        table_name = path.relative_to(DATA_DIR).with_suffix("").as_posix()
        tables.append((table_name, str(path.relative_to(ROOT)), pd.read_csv(path)))

    source_workbook = DATA_DIR / "DRS_deposit_history_EU.xlsx"
    if source_workbook.exists():
        excel = pd.ExcelFile(source_workbook)
        for sheet in excel.sheet_names:
            table = pd.read_excel(source_workbook, sheet_name=sheet)
            tables.append((f"DRS_deposit_history_EU::{sheet}", str(source_workbook.relative_to(ROOT)), table))

    supplemental_sources = pd.DataFrame(
        [
            {
                "source": "Eurostat env_waspac",
                "data_status": "Downloaded into eurostat_packaging_quantities_kg_per_capita.csv",
                "measure": "Generated and recycled packaging kg per capita by material and year",
                "coverage": "Project countries, 2000–2024; missing cells retained",
                "use_in_analysis": "Supplementary Callaway–Sant'Anna outcomes; quantities, not returned-container counts",
                "url": EUROSTAT_PRODUCT,
            },
            {
                "source": "European Commission COM(2026)160, Annex 3",
                "data_status": "Country table transcribed into supd_plastic_bottle_collection_2022.csv",
                "measure": "2022 separate-collection rate for single-use plastic beverage bottles",
                "coverage": "28 countries with a reported numeric rate; Slovenia had no rate",
                "use_in_analysis": "Descriptive cross-check only; one year, not a causal panel; some values exceed 100%",
                "url": SUPD_REPORT,
            },
            {
                "source": "OECD PINE",
                "data_status": "Source registered; country-level records not imported in this build",
                "measure": "Environmental policy instrument inventory, including deposit-refund systems",
                "coverage": "OECD reports 62 DRS instruments in 29 countries; beverage/material fields require record-level validation",
                "use_in_analysis": "Potential validation of DRS dates and instrument design; not used in estimates",
                "url": "https://www.oecd.org/en/data/datasets/policy-instruments-for-the-environment-pine-database.html",
            },
            {
                "source": "Reloop Global Deposit Dashboard / Book",
                "data_status": "Source registered; no harmonized public extract imported",
                "measure": "System design, deposit values, and reported return rates",
                "coverage": "Dashboard advertises system data from 2016; exportability and country-material-year completeness need checking",
                "use_in_analysis": "Potential direct DRS outcome and deposit-intensity source; not used in estimates",
                "url": "https://www.reloopplatform.org/global-deposit-dashboard/",
            },
            {
                "source": "Eurostat env_wasmun",
                "data_status": "Downloaded into eurostat_municipal_waste_kg_per_capita.csv",
                "measure": "Municipal waste generated and recycled in kg per capita",
                "coverage": "Project countries and years; missing cells retained",
                "use_in_analysis": "Context only; not included as a regression control because it is not packaging-specific and could be post-treatment",
                "url": MUNICIPAL_PRODUCT,
            },
        ]
    )
    tables.append(("Supplemental_source_register", "Generated from build_data_catalog.py", supplemental_sources))

    sheet_overrides = {
        "eurostat_packaging_quantities_kg_per_capita": "Eurostat quantities",
        "eurostat_municipal_waste_kg_per_capita": "Municipal waste",
        "supd_plastic_bottle_collection_2022": "SUPD bottles 2022",
        "Supplemental_source_register": "External sources",
    }
    used_names = {"index"}
    prepared_tables = []
    index_rows = []
    for table_name, source_file, frame in tables:
        sheet = _safe_sheet_name(sheet_overrides.get(table_name, table_name), used_names)
        prepared_tables.append((sheet, frame))
        index_rows.append(
            {
                "table_name": table_name,
                "worksheet": sheet,
                "source_file": source_file,
                "rows": len(frame),
                "columns": len(frame.columns),
            }
        )
    index = pd.DataFrame(index_rows).sort_values("table_name")
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        index.to_excel(writer, sheet_name="Index", index=False)
        index_sheet = writer.book["Index"]
        index_sheet.freeze_panes = "A2"
        index_sheet.auto_filter.ref = index_sheet.dimensions
        for column_cells in index_sheet.iter_cols(min_row=1, max_row=len(index) + 1):
            width = max(len(str(cell.value or "")) for cell in column_cells) + 2
            index_sheet.column_dimensions[column_cells[0].column_letter].width = min(width, 65)

        for sheet, frame in prepared_tables:
            frame.to_excel(writer, sheet_name=sheet, index=False)
            worksheet = writer.book[sheet]
            worksheet.freeze_panes = "A2"
            if len(frame.columns):
                worksheet.auto_filter.ref = worksheet.dimensions
            for column_cells in worksheet.iter_cols(min_row=1, max_row=min(len(frame) + 1, 200)):
                column_letter = column_cells[0].column_letter
                width = max(
                    10,
                    min(
                        48,
                        max(
                            len(str(cell.value or ""))
                            for cell in column_cells
                        )
                        + 2,
                    ),
                )
                worksheet.column_dimensions[column_letter].width = width
    return output


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    quantities = collect_eurostat_quantities()
    quantities.to_csv(
        DATA_DIR / "eurostat_packaging_quantities_kg_per_capita.csv",
        index=False,
    )
    municipal = collect_municipal_waste()
    municipal.to_csv(
        DATA_DIR / "eurostat_municipal_waste_kg_per_capita.csv",
        index=False,
    )
    supd = create_supd_2022()
    supd.to_csv(DATA_DIR / "supd_plastic_bottle_collection_2022.csv", index=False)
    workbook = build_workbook()
    print(f"Eurostat quantity rows: {len(quantities)}")
    print(f"Eurostat non-missing generated values: {quantities['generated_kg_per_capita'].notna().sum()}")
    print(f"Eurostat non-missing recycled values: {quantities['recycled_kg_per_capita'].notna().sum()}")
    print(f"Municipal waste rows: {len(municipal)}")
    print(f"SUPD 2022 numeric country rates: {len(supd)}")
    print(f"SUPD rates outside 0–100%: {int(supd['rate_outside_0_100'].sum())}")
    print(f"Unified workbook: {workbook}")


if __name__ == "__main__":
    main()

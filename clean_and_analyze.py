#!/usr/bin/env python3

from __future__ import annotations

import argparse
import calendar
import json
import re
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MONTHS_RU = {
    "январь": 1, "февраль": 2, "март": 3, "апрель": 4, "май": 5,
    "июнь": 6, "июль": 7, "август": 8, "сентябрь": 9,
    "октябрь": 10, "ноябрь": 11, "декабрь": 12,
}
COUNTRY_CODES = {
    "республика казахстан": "KAZ", "казахстан": "KAZ",
    "российская федерация": "RUS", "россия": "RUS",
    "япония": "JPN", "турция": "TUR", "таиланд": "THA",
    "сша": "USA", "германия": "DEU", "uk": "GBR", "великобритания": "GBR",
    "китай": "CHN", "узбекистан": "UZB", "австрия": "AUT", "швеция": "SWE",
    "корея": "KOR", "южная корея": "KOR", "нидерланды": "NLD", "испания": "ESP",
    "бельгия": "BEL", "польша": "POL", "венгрия": "HUN", "белоруссия": "BLR",
    "беларусь": "BLR",
}
COMPANY_ALIASES = {
    "mercur autos": "Mercur Auto",
    "astana motors": "Astana Motors",
    "ммс рус": "MMC RUS",
    "ravon motors kazakstan": "Ravon Motors Kazakhstan",
    "равон моторс казахстан": "Ravon Motors Kazakhstan",
    "caspian motors": "Caspian Motors",
    "каспиан моторс": "Caspian Motors",
    "hino motors": "Hino Motors Kazakhstan",
    "хино моторс казахстан": "Hino Motors Kazakhstan",
}
DROP_SOURCE_COLUMNS = [
    "Год", "Месяц", "Модификация", "Сегмент", "Наименование дилерского центра",
    "Тип клиента", "Форма расчета", "Сегментация Eng", "Локализация производства",
]
RENAME_COLUMNS = {
    "Компания": "Company", "Бренд": "Brand", "Модель": "Model",
    "Год выпуска": "ModelYear", "Страна-производитель": "CountryCode",
    "Вид топлива": "FuelType", "Объём двиг, л,": "EngineVolumeL",
    "Коробка передач": "Transmission", "Тип привода": "DriveType",
    "Регион": "Region", "Количество": "Quantity", "Цена, USD": "UnitPriceUSD",
    "Продажа, USD": "TotalSalesUSD", "Область": "Oblast",
    "Сегментация 2013": "Segment2013", "Класс 2013": "Class2013",
    "Дата продажи": "SaleDate",
}
CATEGORY_COLUMNS = ["FuelType", "Transmission", "DriveType", "Segment2013", "Class2013"]


def clean_text(value: Any) -> Any:
    """Trim whitespace and normalize non-breaking spaces without inventing values."""
    if pd.isna(value):
        return pd.NA
    return re.sub(r"\s+", " ", str(value).replace("\u00a0", " ").strip())


def normalize_company(value: Any) -> Any:
    if pd.isna(value):
        return pd.NA
    value = clean_text(value)
    return COMPANY_ALIASES.get(value.casefold(), value)


def normalize_region(value: Any) -> Any:
    if pd.isna(value):
        return pd.NA
    value = clean_text(value)
    # Keep the conventional lowercase city abbreviation while capitalizing the city.
    if value.upper().startswith("Г."):
        return "г. " + value[2:].strip().title()
    return value.title()


def normalize_fuel(value: Any) -> Any:
    if pd.isna(value):
        return pd.NA
    value = clean_text(value).casefold()
    if value in {"бензин", "бензиновый", "petrol", "gasoline"}:
        return "F"
    if value in {"дизель", "дизельное топливо", "diesel"}:
        return "D"
    if value in {"электричество", "электро", "электрический", "electric"}:
        return "E"
    if value in {"гибрид", "hybrid"}:
        return "HYB"
    return pd.NA


def normalize_drive(value: Any) -> Any:
    if pd.isna(value):
        return pd.NA
    value = clean_text(value).casefold().replace("ё", "е")
    value = re.sub(r"\s+", "", value)
    four_wheel = {"4wd", "awd", "полный", "quattro", "4motion", "4x4", "4х4"}
    two_wheel = {
        "2wd", "ff", "fwd", "передний", "передний(ff)", "задний", "rwd",
        "4x2", "4х2", "4х2.2",
    }
    if value in four_wheel:
        return "4WD"
    if value in two_wheel:
        return "2WD"
    return pd.NA


def normalize_transmission(value: Any) -> Any:
    if pd.isna(value):
        return pd.NA
    original = clean_text(value).upper().replace(" ", "")
    # Normalize visually similar Cyrillic letters in abbreviations.
    translated = original.translate(str.maketrans({
        "А": "A", "Т": "T", "М": "M", "К": "K", "Р": "P",
        "В": "B", "С": "C", "Н": "H", "Х": "X",
    }))
    if translated in {"0", "#Н/Д", "#N/A", "ПЕРЕДНИЙ", "4WD", "TDI", ""}:
        return pd.NA
    if any(token in translated for token in ["AT", "A/T", "AKP", "CVT", "DSG", "DCT", "PDK",
                                              "TRONIC", "TIPTRONIC", "AMT", "POWERSHIFT", "REDUKTOR"]):
        return "Автомат"
    if any(token in translated for token in ["MT", "M/T", "MKP", "MEX", "MANUAL", "5M", "6M"]):
        return "Механика"
    if translated in {"6A", "8A"}:
        return "Автомат"
    return pd.NA


def parse_engine_volume(value: Any) -> float:
    """Parse numeric displacement, excluding text-only and non-litre measurements."""
    if pd.isna(value):
        return np.nan
    source = clean_text(value).upper().replace(",", ".")
    if source in {"#Н/Д", "#N/A", "AT", "MT", ""}:
        return np.nan
    # EV battery capacity is not displacement; encode no combustion displacement as 0 L.
    if "KWH" in source:
        return 0.0
    match = re.search(r"\d+(?:\.\d+)?", source)
    if not match:
        return np.nan
    try:
        return float(match.group(0))
    except ValueError:
        return np.nan


def clean_dataset(source: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame]:
    """Return cleaned data, quality log and deduplicated full source for audit."""
    data = source.copy()
    for column in data.select_dtypes(include="object").columns:
        data[column] = data[column].map(clean_text)
    data["Компания"] = data["Компания"].map(normalize_company)

    empty_rows_removed = int(data.isna().all(axis=1).sum())
    data = data.dropna(how="all").copy()
    rows_after_empty = len(data)
    duplicates_removed = int(data.duplicated().sum())
    data = data.drop_duplicates().copy()
    source_deduplicated = data.copy()

    # Repair a recurring one-column shift in Renault Duster / Sandero records.
    # The source puts displacement in the fuel column; gearbox and drive are shifted too.
    old_fuel = data["Вид топлива"].copy()
    old_engine = data["Объём двиг, л,"].copy()
    old_gearbox = data["Коробка передач"].copy()
    shifted_renault = (
        data["Бренд"].eq("Renault") & data["Модель"].isin(["Duster", "Sandero"])
        & old_fuel.astype("string").str.strip().str.match(r"^(?:2|1,6|1\.6)$", na=False)
    )
    data.loc[shifted_renault, "Объём двиг, л,"] = old_fuel.loc[shifted_renault]
    data.loc[shifted_renault, "Вид топлива"] = "Бензин"
    shifted_duster = shifted_renault & data["Модель"].eq("Duster")
    data.loc[shifted_duster, "Коробка передач"] = old_engine.loc[shifted_duster]
    data.loc[shifted_duster, "Тип привода"] = old_gearbox.loc[shifted_duster]

    # Derive month-end date, then discard source Year and Month fields.
    month_number = data["Месяц"].astype("string").str.casefold().map(MONTHS_RU)
    year_number = pd.to_numeric(data["Год"], errors="coerce")
    sale_dates = []
    for year, month in zip(year_number, month_number):
        if pd.isna(year) or pd.isna(month):
            sale_dates.append(pd.NaT)
        else:
            sale_dates.append(pd.Timestamp(int(year), int(month), calendar.monthrange(int(year), int(month))[1]))
    data["Дата продажи"] = pd.to_datetime(sale_dates)

    # Normalize model year values, e.g. "2 019" and non-breaking-space variants.
    data["Год выпуска"] = pd.to_numeric(
        data["Год выпуска"].astype("string").str.replace("\u00a0", "", regex=False)
        .str.replace(" ", "", regex=False), errors="coerce"
    ).astype("Int64")

    # Standard country codes ALPHA-3.
    data["Страна-производитель"] = data["Страна-производитель"].map(
        lambda value: COUNTRY_CODES.get(clean_text(value).casefold(), pd.NA) if not pd.isna(value) else pd.NA
    )

    # Standard fuel categories. The Renault shift is repaired above before this mapping.
    data["Вид топлива"] = data["Вид топлива"].map(normalize_fuel)
    jaguar_ipace_mask = data["Бренд"].eq("Jaguar") & data["Модель"].eq("I-Pace")
    jaguar_fuel_missing = jaguar_ipace_mask & data["Вид топлива"].isna()
    data.loc[jaguar_fuel_missing, "Вид топлива"] = "E"

    # Numeric engine displacement and documented model-specific corrections.
    original_engine = data["Объём двиг, л,"].copy()
    engine = data["Объём двиг, л,"].map(parse_engine_volume)
    niva = data["Бренд"].eq("Chevrolet") & data["Модель"].eq("Niva")
    niva_bad = niva & ~original_engine.astype("string").str.strip().isin(["1,7", "1.7"])
    engine.loc[niva] = 1.7  # Chevrolet Niva displacement is 1.7 L; source contains 25 corrupted values.
    jaguar_ipace = data["Бренд"].eq("Jaguar") & data["Модель"].eq("I-Pace")
    engine.loc[jaguar_ipace] = 0.0  # 400 L.S. is electric motor power, not litres.
    ankai_kwh = original_engine.astype("string").str.contains("KWH", case=False, na=False)
    engine.loc[ankai_kwh] = 0.0  # 88 kWh is battery capacity, not engine displacement.
    polo_bad = data["Бренд"].eq("Volkswagen") & data["Модель"].eq("Polo") & engine.gt(4)
    engine.loc[polo_bad] = 1.6  # One 8.7 L outlier; other Polo records are predominantly 1.6 L.
    isuzu_bad = data["Бренд"].eq("Isuzu") & data["Модель"].eq("NMR") & engine.gt(7)
    engine.loc[isuzu_bad] = 3.0  # One 8.7 L outlier; other NMR records show 3.0 L.
    data["Объём двиг, л,"] = engine

    data["Коробка передач"] = data["Коробка передач"].map(normalize_transmission)
    data["Тип привода"] = data["Тип привода"].map(normalize_drive)
    data["Регион"] = data["Регион"].map(normalize_region)
    data["Область"] = data["Область"].map(normalize_region)

    # Numeric fields. Six blank quantities correspond to zero-value records; fill only those.
    data["Количество"] = pd.to_numeric(data["Количество"], errors="coerce")
    data["Цена, USD"] = pd.to_numeric(data["Цена, USD"], errors="coerce")
    data["Продажа, USD"] = pd.to_numeric(data["Продажа, USD"], errors="coerce")
    quantity_missing_before_fill = int(data["Количество"].isna().sum())
    data.loc[data["Количество"].isna() & data["Продажа, USD"].eq(0), "Количество"] = 0

    # Preserve return and wholesale activity as analyzable flags.
    data["IsReturn"] = data["Количество"].lt(0)
    data["IsWholesale"] = data["Количество"].ge(50)

    # Exclude columns specified as non-analytical in the assignment.
    data = data.drop(columns=[column for column in DROP_SOURCE_COLUMNS if column in data.columns])
    data = data.rename(columns=RENAME_COLUMNS)
    for column in CATEGORY_COLUMNS:
        if column in data.columns:
            data[column] = data[column].astype("category")

    # After projecting away fields such as dealer, payment form and customer type, some
    # genuine source rows become identical on the retained analytical columns. Keep them:
    # dropping them would understate units and revenue. Record this projection collision.
    projected_duplicate_mask = data.duplicated(keep="first")

    quality = {
        "source_rows": int(len(source)),
        "empty_rows_removed": empty_rows_removed,
        "duplicates_removed_after_alias_normalization": duplicates_removed,
        "clean_rows": int(len(data)),
        "post_projection_identical_rows_retained": int(projected_duplicate_mask.sum()),
        "units_in_post_projection_identical_rows": float(data.loc[projected_duplicate_mask, "Quantity"].sum()),
        "revenue_usd_in_post_projection_identical_rows": float(data.loc[projected_duplicate_mask, "TotalSalesUSD"].sum()),
        "companies_after_standardization": int(data["Company"].nunique()),
        "quantity_missing_before_fill": quantity_missing_before_fill,
        "quantity_missing_after_fill": int(data["Quantity"].isna().sum()),
        "renault_misaligned_rows_repaired": int(shifted_renault.sum()),
        "chevrolet_niva_anomaly_rows_repaired": int(niva_bad.sum()),
        "jaguar_i_pace_rows_engine_set_to_zero": int(jaguar_ipace.sum()),
        "jaguar_i_pace_missing_fuel_inferred_as_electric": int(jaguar_fuel_missing.sum()),
        "ankai_ev_battery_capacity_rows_set_to_zero": int(ankai_kwh.sum()),
        "volkswagen_polo_engine_outlier_rows_repaired": int(polo_bad.sum()),
        "isuzu_nmr_engine_outlier_rows_repaired": int(isuzu_bad.sum()),
        "return_rows": int(data["IsReturn"].sum()),
        "wholesale_rows_50_plus_units": int(data["IsWholesale"].sum()),
        "country_code_unmapped_rows": int(data["CountryCode"].isna().sum()),
        "price_sales_reconciliation_max_abs_usd": float(
            (data["TotalSalesUSD"] - data["UnitPriceUSD"] * data["Quantity"]).abs().max()
        ),
    }
    # A generated surrogate key preserves separate source records that became identical
    # only because low-value dimensions were removed from the analysis table.
    data.insert(0, "RecordID", np.arange(1, len(data) + 1, dtype=np.int64))
    return data, quality, source_deduplicated


def safe_number(value: Any) -> Any:
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and np.isnan(value):
        return None
    return value


def build_analysis(data: pd.DataFrame, source_deduplicated: pd.DataFrame, quality: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    market_units = float(data["Quantity"].sum())
    market_revenue = float(data["TotalSalesUSD"].sum())
    market_records = int(len(data))
    average_record_sales = float(data["TotalSalesUSD"].mean())
    weighted_market_price = market_revenue / market_units

    mercur = data.loc[data["Company"].eq("Mercur Auto")].copy()
    mercur_units = float(mercur["Quantity"].sum())
    mercur_revenue = float(mercur["TotalSalesUSD"].sum())
    mercur_records = int(len(mercur))
    mercur_avg_record_sales = float(mercur["TotalSalesUSD"].mean())
    weighted_mercur_price = mercur_revenue / mercur_units

    # A sensitivity perimeter: add other companies' rows whose dealer-centre name contains Mercur.
    dealer_col = "Наименование дилерского центра"
    dealer_labels = source_deduplicated[dealer_col].astype("string").str.contains("mercur|меркур", case=False, na=False)
    extra_mask = dealer_labels & ~source_deduplicated["Компания"].eq("Mercur Auto")
    extra_indices = source_deduplicated.index[extra_mask]
    extra_rows = data.loc[data.index.intersection(extra_indices)]
    expanded_mercur_units = mercur_units + float(extra_rows["Quantity"].sum())
    expanded_mercur_revenue = mercur_revenue + float(extra_rows["TotalSalesUSD"].sum())

    monthly = data.groupby("SaleDate", observed=True).agg(
        MarketRecords=("Company", "size"), MarketUnits=("Quantity", "sum"), MarketRevenue=("TotalSalesUSD", "sum")
    )
    monthly_mercur = mercur.groupby("SaleDate", observed=True).agg(
        MercurRecords=("Company", "size"), MercurUnits=("Quantity", "sum"), MercurRevenue=("TotalSalesUSD", "sum")
    )
    monthly = monthly.join(monthly_mercur, how="left").fillna(0).reset_index()
    monthly.to_csv(out_dir / "monthly_market_and_mercur.csv", index=False, encoding="utf-8-sig", date_format="%Y-%m-%d")

    def share_table(dimension: str, filename: str) -> pd.DataFrame:
        market = data.groupby(dimension, observed=True).agg(
            MarketUnits=("Quantity", "sum"), MarketRevenue=("TotalSalesUSD", "sum"), MarketRecords=("Company", "size")
        )
        company = mercur.groupby(dimension, observed=True).agg(
            MercurUnits=("Quantity", "sum"), MercurRevenue=("TotalSalesUSD", "sum"), MercurRecords=("Company", "size")
        )
        table = market.join(company, how="left").fillna(0)
        table["UnitSharePct"] = 100 * table["MercurUnits"] / table["MarketUnits"].replace(0, np.nan)
        table["RevenueSharePct"] = 100 * table["MercurRevenue"] / table["MarketRevenue"].replace(0, np.nan)
        table = table.reset_index().sort_values("MercurUnits", ascending=False)
        table.to_csv(out_dir / filename, index=False, encoding="utf-8-sig")
        return table

    brand_share = share_table("Brand", "mercur_brand_market_share.csv")
    region_share = share_table("Region", "mercur_region_market_share.csv")
    segment_share = share_table("Segment2013", "mercur_segment_market_share.csv")
    class_share = share_table("Class2013", "mercur_class_market_share.csv")

    top_brands = data.groupby("Brand", observed=True).agg(
        Units=("Quantity", "sum"), RevenueUSD=("TotalSalesUSD", "sum"), Records=("Company", "size")
    ).sort_values("Units", ascending=False).reset_index()
    top_models = data.groupby(["Brand", "Model"], observed=True).agg(
        Units=("Quantity", "sum"), RevenueUSD=("TotalSalesUSD", "sum")
    ).sort_values("Units", ascending=False).reset_index()
    top_regions = data.groupby("Region", observed=True).agg(
        Units=("Quantity", "sum"), RevenueUSD=("TotalSalesUSD", "sum")
    ).sort_values("Units", ascending=False).reset_index()
    top_brands.to_csv(out_dir / "market_brands.csv", index=False, encoding="utf-8-sig")
    top_models.to_csv(out_dir / "market_models.csv", index=False, encoding="utf-8-sig")
    top_regions.to_csv(out_dir / "market_regions.csv", index=False, encoding="utf-8-sig")

    fuel_rows = data["FuelType"].value_counts(dropna=True)
    transmission_rows = data["Transmission"].value_counts(dropna=True)
    drive_rows = data["DriveType"].value_counts(dropna=True)
    monthly_market = data.groupby("SaleDate", observed=True)["Quantity"].sum()
    monthly_mercur_units = mercur.groupby("SaleDate", observed=True)["Quantity"].sum()

    # Summary statistics.
    summary: dict[str, Any] = {
        "quality": quality,
        "market": {
            "records": market_records, "net_units": market_units, "revenue_usd": market_revenue,
            "average_record_sales_usd": average_record_sales,
            "average_unit_price_usd": float(data["UnitPriceUSD"].mean()),
            "median_unit_price_usd": float(data["UnitPriceUSD"].median()),
            "weighted_average_selling_price_usd": weighted_market_price,
            "engine_median_l": safe_number(data["EngineVolumeL"].median()),
            "engine_mean_l": safe_number(data["EngineVolumeL"].mean()),
            "engine_missing_records": int(data["EngineVolumeL"].isna().sum()),
            "model_year_distribution_units": {str(k): safe_number(v) for k, v in data.groupby("ModelYear", dropna=False)["Quantity"].sum().items()},
            "model_year_missing_records": int(data["ModelYear"].isna().sum()),
            "price_p05_usd": float(data["UnitPriceUSD"].quantile(.05)),
            "price_p50_usd": float(data["UnitPriceUSD"].quantile(.50)),
            "price_p95_usd": float(data["UnitPriceUSD"].quantile(.95)),
            "price_p99_usd": float(data["UnitPriceUSD"].quantile(.99)),
            "price_min_usd": float(data["UnitPriceUSD"].min()),
            "price_max_usd": float(data["UnitPriceUSD"].max()),
            "fuel_missing_records": int(data["FuelType"].isna().sum()),
            "transmission_missing_records": int(data["Transmission"].isna().sum()),
            "drive_missing_records": int(data["DriveType"].isna().sum()),
            "fuel_record_counts": {str(k): int(v) for k, v in fuel_rows.items()},
            "transmission_record_counts": {str(k): int(v) for k, v in transmission_rows.items()},
            "drive_record_counts": {str(k): int(v) for k, v in drive_rows.items()},
            "fuel_unit_counts": {str(k): safe_number(v) for k, v in data.groupby("FuelType", observed=True)["Quantity"].sum().items()},
            "transmission_unit_counts": {str(k): safe_number(v) for k, v in data.groupby("Transmission", observed=True)["Quantity"].sum().items()},
            "drive_unit_counts": {str(k): safe_number(v) for k, v in data.groupby("DriveType", observed=True)["Quantity"].sum().items()},
            "top_brands_by_units": top_brands.head(10).to_dict(orient="records"),
            "top_models_by_units": top_models.head(10).to_dict(orient="records"),
            "top_regions_by_units": top_regions.head(10).to_dict(orient="records"),
            "segment_units": {str(k): safe_number(v) for k, v in data.groupby("Segment2013", observed=True)["Quantity"].sum().items()},
            "monthly": monthly.to_dict(orient="records"),
            "peak_month": str(monthly_market.idxmax().date()),
            "peak_month_units": safe_number(monthly_market.max()),
            "minimum_month": str(monthly_market.idxmin().date()),
            "minimum_month_units": safe_number(monthly_market.min()),
            "wholesale_units": float(data.loc[data["IsWholesale"], "Quantity"].sum()),
            "wholesale_unit_share_pct": float(100 * data.loc[data["IsWholesale"], "Quantity"].sum() / market_units),
        },
        "mercur_auto": {
            "records": mercur_records, "net_units": mercur_units, "revenue_usd": mercur_revenue,
            "record_share_pct": 100 * mercur_records / market_records,
            "unit_share_pct": 100 * mercur_units / market_units,
            "revenue_share_pct": 100 * mercur_revenue / market_revenue,
            "average_record_sales_usd": mercur_avg_record_sales,
            "weighted_average_selling_price_usd": weighted_mercur_price,
            "weighted_price_premium_vs_market_pct": 100 * (weighted_mercur_price / weighted_market_price - 1),
            "average_record_sales_vs_market_pct": 100 * (mercur_avg_record_sales / average_record_sales - 1),
            "units_by_brand": {str(k): safe_number(v) for k, v in mercur.groupby("Brand", observed=True)["Quantity"].sum().sort_values(ascending=False).items()},
            "revenue_by_brand": {str(k): safe_number(v) for k, v in mercur.groupby("Brand", observed=True)["TotalSalesUSD"].sum().sort_values(ascending=False).items()},
            "units_by_region": {str(k): safe_number(v) for k, v in mercur.groupby("Region", observed=True)["Quantity"].sum().sort_values(ascending=False).items()},
            "units_by_segment": {str(k): safe_number(v) for k, v in mercur.groupby("Segment2013", observed=True)["Quantity"].sum().sort_values(ascending=False).items()},
            "brand_market_share": brand_share.loc[brand_share["MercurUnits"] > 0].to_dict(orient="records"),
            "region_market_share": region_share.loc[region_share["MercurUnits"] > 0].to_dict(orient="records"),
            "segment_market_share": segment_share.loc[segment_share["MercurUnits"] > 0].to_dict(orient="records"),
            "monthly_units": {str(k.date()): safe_number(v) for k, v in monthly_mercur_units.items()},
            "may_to_june_unit_change_pct": float(100 * (monthly_mercur_units.get(pd.Timestamp("2019-06-30"), 0) /
                monthly_mercur_units.get(pd.Timestamp("2019-05-31"), np.nan) - 1)),
        },
        "mercur_outlet_sensitivity": {
            "additional_non_company_rows_at_mercur_named_dealers": int(len(extra_rows)),
            "additional_units": float(extra_rows["Quantity"].sum()),
            "additional_revenue_usd": float(extra_rows["TotalSalesUSD"].sum()),
            "expanded_units": expanded_mercur_units,
            "expanded_revenue_usd": expanded_mercur_revenue,
            "expanded_unit_share_pct": 100 * expanded_mercur_units / market_units,
            "expanded_revenue_share_pct": 100 * expanded_mercur_revenue / market_revenue,
        },
    }

    # Detailed distributions requested in the EDA brief.
    engine_band_labels = [
        "0 л (электро)", "До 1,5 л", "1,5–1,99 л", "2,0–2,49 л",
        "2,5–2,99 л", "3,0–3,99 л", "4,0–4,99 л", "5,0–5,99 л", "6,0 л и более",
    ]
    def engine_band(value: Any) -> Any:
        if pd.isna(value):
            return pd.NA
        value = float(value)
        if value == 0:
            return engine_band_labels[0]
        if value < 1.5:
            return engine_band_labels[1]
        if value < 2.0:
            return engine_band_labels[2]
        if value < 2.5:
            return engine_band_labels[3]
        if value < 3.0:
            return engine_band_labels[4]
        if value < 4.0:
            return engine_band_labels[5]
        if value < 5.0:
            return engine_band_labels[6]
        if value < 6.0:
            return engine_band_labels[7]
        return engine_band_labels[8]

    engine_distribution = data.assign(EngineBand=data["EngineVolumeL"].map(engine_band)).groupby(
        "EngineBand", dropna=True, observed=True
    ).agg(Records=("RecordID", "count"), Units=("Quantity", "sum")).reindex(engine_band_labels).fillna(0).reset_index()
    engine_distribution.to_csv(out_dir / "engine_volume_distribution.csv", index=False, encoding="utf-8-sig")

    year_distribution = data.groupby("ModelYear", dropna=False).agg(
        Records=("RecordID", "count"), Units=("Quantity", "sum")
    ).reset_index()
    year_distribution["ModelYear"] = year_distribution["ModelYear"].astype("string").fillna("Не указан").astype(str)
    year_distribution["SharePct"] = 100 * year_distribution["Units"] / market_units
    year_distribution["_sort"] = pd.to_numeric(year_distribution["ModelYear"], errors="coerce")
    year_distribution = year_distribution.sort_values(["_sort", "ModelYear"], na_position="last").drop(columns="_sort")
    year_distribution.to_csv(out_dir / "model_year_distribution.csv", index=False, encoding="utf-8-sig")

    # Charts are saved separately and embedded into the report.
    plt.rcParams["font.family"] = "DejaVu Sans"
    months_labels = ["Янв", "Фев", "Мар", "Апр", "Май", "Июн", "Июл", "Авг", "Сен"]
    fig, ax = plt.subplots(figsize=(8.4, 4.1))
    x = np.arange(len(monthly))
    market_line = ax.plot(x, monthly["MarketUnits"], marker="o", linewidth=2, label="Рынок")
    ax.set_xticks(x, months_labels)
    ax.set_ylabel("Продажи рынка, шт.")
    ax.set_title("Продажи по месяцам: рынок и Mercur Auto")
    ax.grid(axis="y", alpha=.25)
    ax2 = ax.twinx()
    mercur_line = ax2.plot(x, monthly["MercurUnits"], marker="s", linewidth=2, linestyle="--", label="Mercur Auto")
    ax2.set_ylabel("Продажи Mercur Auto, шт.")
    lines = market_line + mercur_line
    ax.legend(lines, [line.get_label() for line in lines], frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(out_dir / "monthly_sales.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    chart_brands = top_brands.head(10).sort_values("Units")
    ax.barh(chart_brands["Brand"], chart_brands["Units"])
    ax.set_xlabel("Продано автомобилей, шт.")
    ax.set_title("Топ-10 брендов рынка по количеству")
    ax.grid(axis="x", alpha=.25)
    fig.tight_layout()
    fig.savefig(out_dir / "top_brands.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    chart_regions = top_regions.head(10).sort_values("Units")
    ax.barh(chart_regions["Region"], chart_regions["Units"])
    ax.set_xlabel("Продано автомобилей, шт.")
    ax.set_title("Топ-10 регионов по количеству продаж")
    ax.grid(axis="x", alpha=.25)
    fig.tight_layout()
    fig.savefig(out_dir / "top_regions.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.4, 4.1))
    upper = float(data["UnitPriceUSD"].quantile(.99))
    ax.hist(data["UnitPriceUSD"].clip(upper=upper).dropna(), bins=35, edgecolor="black", linewidth=.35)
    ax.set_xlabel("Цена автомобиля, USD (значения выше 99-го перцентиля обрезаны на графике)")
    ax.set_ylabel("Количество записей")
    ax.set_title("Распределение цены автомобиля")
    ax.grid(axis="y", alpha=.2)
    fig.tight_layout()
    fig.savefig(out_dir / "price_distribution.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.4, 4.1))
    ax.bar(engine_distribution["EngineBand"], engine_distribution["Records"])
    ax.set_ylabel("Количество записей")
    ax.set_title("Распределение объёма двигателя")
    ax.tick_params(axis="x", labelrotation=25)
    ax.grid(axis="y", alpha=.25)
    fig.tight_layout()
    fig.savefig(out_dir / "engine_volume_distribution.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.4, 4.1))
    ax.bar(year_distribution["ModelYear"], year_distribution["Units"])
    ax.set_xlabel("Год выпуска")
    ax.set_ylabel("Количество автомобилей, шт.")
    ax.set_title("Распределение продаж по году выпуска")
    ax.tick_params(axis="x", labelrotation=25)
    ax.grid(axis="y", alpha=.25)
    fig.tight_layout()
    fig.savefig(out_dir / "model_year_distribution.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.4, 4.1))
    trans_chart = data["Transmission"].value_counts().reindex(["Автомат", "Механика"]).dropna()
    ax.bar(trans_chart.index.astype(str), trans_chart.values)
    ax.set_ylabel("Количество записей")
    ax.set_title("Структура продаж по типу трансмиссии")
    ax.grid(axis="y", alpha=.25)
    fig.tight_layout()
    fig.savefig(out_dir / "transmission_mix.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.4, 4.1))
    merc_brand_rev = mercur.groupby("Brand", observed=True)["TotalSalesUSD"].sum().sort_values()
    ax.barh(merc_brand_rev.index.astype(str), merc_brand_rev.values / 1_000_000)
    ax.set_xlabel("Выручка, млн USD")
    ax.set_title("Структура выручки Mercur Auto по брендам")
    ax.grid(axis="x", alpha=.25)
    fig.tight_layout()
    fig.savefig(out_dir / "mercur_brand_revenue.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    with open(out_dir / "analysis_summary.json", "w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2, default=safe_number)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Очистка и анализ продаж автомобилей Казахстана за 2019 год")
    parser.add_argument("--input", required=True, help="Путь к исходному CSV")
    parser.add_argument("--output-dir", default="output", help="Папка для итоговых артефактов")
    args = parser.parse_args()

    input_path = Path(args.input)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    source = pd.read_csv(input_path, sep=";", decimal=",", encoding="utf-8-sig", low_memory=False)
    cleaned, quality, source_deduplicated = clean_dataset(source)
    cleaned.to_csv(
        out_dir / "autokz2019_cleaned.csv", index=False, encoding="utf-8-sig",
        date_format="%Y-%m-%d", float_format="%.6f",
    )
    summary = build_analysis(cleaned, source_deduplicated, quality, out_dir)

    print(f"Исходный размер: {source.shape[0]:,} строк × {source.shape[1]} столбцов")
    print(f"Итоговый размер: {cleaned.shape[0]:,} строк × {cleaned.shape[1]} столбцов")
    print(f"Дубликатов удалено: {quality['duplicates_removed_after_alias_normalization']:,}")
    print(f"Продажи рынка: {summary['market']['net_units']:,.0f} авто; выручка ${summary['market']['revenue_usd']:,.2f}")
    print(f"Mercur Auto: {summary['mercur_auto']['net_units']:,.0f} авто; доля по количеству {summary['mercur_auto']['unit_share_pct']:.2f}%")
    print(f"Итоги сохранены в: {out_dir.resolve()}")


if __name__ == "__main__":
    main()

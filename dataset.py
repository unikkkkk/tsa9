import warnings

import pandas as pd

from config import (
    BIRTH_FILE, INDICATOR, REGION_COL, COUNTRY, PERIODICITY, TOTAL_KEY,
    FIRST_MONTH, LAST_MONTH, DROP_REGIONS, BREAK_YEAR, BREAK_REGIONS,
)

TOTAL_VALUES = {"Усього", "Загалом", "Не застосовується"}

warnings.filterwarnings("ignore", message="Workbook contains no default style")


def load_births() -> pd.DataFrame:
    if not BIRTH_FILE.exists():
        raise FileNotFoundError(f"{BIRTH_FILE} missing, copy 2_dataset_POPULATION_BIRTH.xlsx to data/")
    raw = pd.read_excel(BIRTH_FILE)
    raw.columns = raw.columns.map(str)
    dims = raw.columns[2:raw.columns.get_loc("Періодичність")]
    mask = (raw["Показник"] == INDICATOR) & (raw["Періодичність"] == PERIODICITY)
    mask &= raw[dims].isin(TOTAL_VALUES).all(axis=1)
    months = [c for c in raw.columns if "-M" in c and FIRST_MONTH <= c <= LAST_MONTH]
    cumulative = raw.loc[mask].set_index(REGION_COL)[months].apply(pd.to_numeric).T
    cumulative.index = pd.to_datetime(cumulative.index.str.replace("-M", "-"))
    cumulative.columns.name = None
    print(f"[INFO] Parsed {BIRTH_FILE.name}: {raw.shape[0]} rows, {cumulative.shape[1]} territories, "
          f"{len(months)} months")
    return cumulative


def to_monthly(cumulative: pd.DataFrame) -> pd.DataFrame:
    yearly = cumulative.groupby(cumulative.index.year)
    return yearly.diff().fillna(cumulative)


def build_hierarchy(monthly: pd.DataFrame) -> pd.DataFrame:
    regions = monthly.drop(columns=DROP_REGIONS + [COUNTRY])
    regions = regions[regions.sum().sort_values(ascending=False).index]
    regions.insert(0, TOTAL_KEY, regions.sum(axis=1))
    return regions.astype(float)


def seasonal_indices(series: pd.Series) -> list[float]:
    yearly_mean = series.groupby(series.index.year).transform("mean")
    ratio = series / yearly_mean
    return ratio.groupby(series.index.month).mean().round(4).tolist()


def describe_births(cumulative: pd.DataFrame, monthly: pd.DataFrame, hierarchy: pd.DataFrame) -> dict:
    total = hierarchy[TOTAL_KEY]
    regions = hierarchy.drop(columns=TOTAL_KEY)
    gap = monthly[COUNTRY] - total
    after = gap.index.year >= BREAK_YEAR
    annual = total.groupby(total.index.year).sum()
    regional_annual = regions.groupby(regions.index.year).sum()
    shares = regional_annual.div(annual, axis=0)
    first, last = int(annual.index[0]), int(annual.index[-1])
    return {
        "territories":    cumulative.shape[1],
        "months":         len(hierarchy),
        "period":         [hierarchy.index[0].strftime("%Y-%m"), hierarchy.index[-1].strftime("%Y-%m")],
        "regions":        regions.shape[1],
        "dropped_regions": {name: monthly[name].last_valid_index().strftime("%Y-%m") for name in DROP_REGIONS},
        "min_monthly":    int(regions.min().min()),
        "gap_after_break_max_abs": float(gap[after].abs().max()),
        "gap_before_break_mean":   round(float(gap[~after].mean()), 1),
        "annual_total":   {int(y): int(v) for y, v in annual.items()},
        "peak_year":      int(annual.idxmax()),
        "change_peak_to_last_pct": round(float((annual.iloc[-1] / annual.max() - 1) * 100), 2),
        "seasonal_index": seasonal_indices(total),
        "shares": {name: {str(first): round(float(shares.loc[first, name]), 4),
                          str(last): round(float(shares.loc[last, name]), 4)}
                   for name in regions.columns},
        "break_drop_pct": {name: round(float((regional_annual.loc[BREAK_YEAR + 1, name]
                                              / regional_annual.loc[BREAK_YEAR - 1, name] - 1) * 100), 1)
                           for name in BREAK_REGIONS},
    }

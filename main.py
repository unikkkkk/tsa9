import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from config import (
    OUTPUT_DIR, OUTPUT_FILES, TOTAL_KEY, TOTAL_LABEL, HW_PARAMS, TEST_MONTHS, HORIZON_MONTHS, TD_START,
)
from dataset import load_births, to_monthly, build_hierarchy, describe_births
from hierarchy import bottom_up, coherence_error, forecast_metrics, ahp_proportions
from forecast import forecast_hierarchy

METHOD_LABELS = {"base": "базовий прогноз", "BU": "bottom-up",
                 "TD": f"top-down, частки з {TD_START[:4]}", "TD_full": "top-down, частки з 2005"}
METHOD_COLORS = {"base": "#9e9e9e", "BU": "#3a7bd5", "TD": "#e53935", "TD_full": "#4caf50"}
FINAL_METHODS = ("BU", "TD")
MONTHS_UA = ["січ", "лют", "бер", "кві", "тра", "чер", "лип", "сер", "вер", "жов", "лис", "гру"]
CONTEXT_START = "2017-01"


def _save_json(payload: dict, key: str) -> None:
    OUTPUT_FILES[key].write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Saved {OUTPUT_FILES[key]}")


def _save_csv(df: pd.DataFrame, key: str) -> None:
    df.to_csv(str(OUTPUT_FILES[key]), sep=";", index=False, encoding="utf-8")
    print(f"[OK] Saved {OUTPUT_FILES[key]} ({len(df)} rows)")


def _save_plot(fig: plt.Figure, key: str, rect: tuple | None = None) -> None:
    fig.tight_layout(rect=rect)
    fig.savefig(str(OUTPUT_FILES[key]), dpi=150)
    plt.close(fig)
    print(f"[OK] Saved {OUTPUT_FILES[key]}")


def _with_date(df: pd.DataFrame) -> pd.DataFrame:
    out = df.rename(columns={TOTAL_KEY: TOTAL_LABEL}).round(1)
    out.insert(0, "date", df.index.strftime("%Y-%m"))
    return out


def _long_table(forecasts: dict[str, pd.DataFrame], actual: pd.DataFrame | None) -> pd.DataFrame:
    frames = {"actual": actual} if actual is not None else {}
    frames |= forecasts
    stacked = {name: df.stack().rename(name) for name, df in frames.items()}
    table = pd.concat(stacked.values(), axis=1).reset_index()
    table.columns = ["date", "series", *stacked.keys()]
    table["date"] = table["date"].dt.strftime("%Y-%m")
    table["series"] = table["series"].replace(TOTAL_KEY, TOTAL_LABEL)
    return table.round(1)


def _plot_country(hierarchy: pd.DataFrame, summary: dict) -> None:
    total = hierarchy[TOTAL_KEY] / 1000
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [2.2, 1]})
    left.plot(total.index, total, color="#9e9e9e", linewidth=1, label="помісячні дані")
    left.plot(total.index, total.rolling(12, center=True).mean(), color="#e53935",
              label="ковзне середнє, 12 міс.")
    left.set_title(f"Народжуваність, {TOTAL_LABEL}")
    left.set_xlabel("дата"); left.set_ylabel("тис. живонароджених за місяць"); left.legend()
    right.bar(MONTHS_UA, summary["seasonal_index"], color="#3a7bd5")
    right.axhline(1, color="#e53935", linewidth=1)
    right.set_ylim(0.8, 1.15)
    right.tick_params(axis="x", labelsize=8)
    right.set_title("Сезонні індекси")
    right.set_xlabel("місяць"); right.set_ylabel("частка від середнього за рік")
    _save_plot(fig, "country_chart")


def _plot_shares(summary: dict) -> None:
    years = list(next(iter(summary["shares"].values())).keys())
    names = list(summary["shares"].keys())[::-1]
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(10, 8))
    for offset, year, color in zip((-0.2, 0.2), years, ("#9e9e9e", "#3a7bd5")):
        ax.barh(y + offset, [summary["shares"][n][year] * 100 for n in names], height=0.4,
                color=color, label=f"{year} рік")
    ax.set_yticks(y, names)
    ax.set_title("Частка регіонів у народжуваності країни")
    ax.set_xlabel("частка, %"); ax.legend()
    _save_plot(fig, "shares_chart")


def _plot_country_forecast(history: pd.DataFrame, forecasts: dict[str, pd.DataFrame],
                           title: str, key: str) -> None:
    shown = history.loc[CONTEXT_START:, TOTAL_KEY] / 1000
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(shown.index, shown, color="#000000", linewidth=1.2, label="фактичні дані")
    for method, forecast in forecasts.items():
        ax.plot(forecast.index, forecast[TOTAL_KEY] / 1000, color=METHOD_COLORS[method],
                linewidth=1.4, label=METHOD_LABELS[method])
    ax.set_title(title)
    ax.set_xlabel("дата"); ax.set_ylabel("тис. живонароджених за місяць"); ax.legend()
    _save_plot(fig, key)


def _plot_region_grid(history: pd.DataFrame, forecasts: dict[str, pd.DataFrame],
                      title: str, key: str) -> None:
    regions = [c for c in history.columns if c != TOTAL_KEY]
    shown = history.loc[CONTEXT_START:] / 1000
    fig, axes = plt.subplots(5, 5, figsize=(16, 13), sharex=True)
    for ax, region in zip(axes.ravel(), regions):
        ax.plot(shown.index, shown[region], color="#000000", linewidth=0.8)
        for method, forecast in forecasts.items():
            ax.plot(forecast.index, forecast[region] / 1000, color=METHOD_COLORS[method], linewidth=1.1)
        ax.set_title(region, fontsize=10)
        ax.tick_params(labelsize=7)
        ax.tick_params(axis="x", labelrotation=45)
    handles = [plt.Line2D([], [], color="#000000", label="фактичні дані")]
    handles += [plt.Line2D([], [], color=METHOD_COLORS[m], label=METHOD_LABELS[m]) for m in forecasts]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=11)
    fig.suptitle(f"{title}, тис. живонароджених за місяць", fontsize=13)
    _save_plot(fig, key, rect=(0, 0.03, 1, 1))


def _plot_mape(metrics: pd.DataFrame, regions: list[str]) -> None:
    pivot = metrics.pivot(index="series", columns="method", values="mape").loc[regions[::-1]]
    y = np.arange(len(regions))
    methods = ["BU", "TD", "TD_full"]
    fig, ax = plt.subplots(figsize=(10, 9))
    for i, method in enumerate(methods):
        ax.barh(y + (i - 1) * 0.27, pivot[method], height=0.27, color=METHOD_COLORS[method],
                label=METHOD_LABELS[method])
    ax.set_yticks(y, pivot.index)
    ax.set_title(f"MAPE прогнозу на контрольній ділянці ({TEST_MONTHS} міс.)")
    ax.set_xlabel("MAPE, %"); ax.legend()
    _save_plot(fig, "mape_chart")


def _annual_table(hierarchy: pd.DataFrame, final: dict[str, pd.DataFrame]) -> pd.DataFrame:
    last_year = hierarchy.index[-1].year
    table = pd.DataFrame({f"fact_{last_year}": hierarchy.loc[str(last_year)].sum()})
    for method in FINAL_METHODS:
        yearly = final[method].groupby(final[method].index.year).sum()
        for year, row in yearly.iterrows():
            table[f"{method}_{year}"] = row
    table = table.round(0).astype(int).reset_index(names="region")
    table["region"] = table["region"].replace(TOTAL_KEY, TOTAL_LABEL)
    return table


def _summarise_test(metrics: pd.DataFrame, forecasts: dict[str, pd.DataFrame]) -> dict:
    regions = metrics[metrics["series"] != TOTAL_KEY]
    country = metrics[metrics["series"] == TOTAL_KEY].set_index("method")
    pivot = regions.pivot(index="series", columns="method", values="mape")
    return {method: {
        "country_mape":        round(float(country.loc[method, "mape"]), 3),
        "country_rmse":        round(float(country.loc[method, "rmse"]), 1),
        "regions_mean_mape":   round(float(pivot[method].mean()), 3),
        "regions_median_mape": round(float(pivot[method].median()), 3),
        "regions_better_than_bu": int((pivot[method] < pivot["BU"]).sum()) if method.startswith("TD") else None,
        "coherence_max_abs":   round(coherence_error(forecasts[method]), 6),
    } for method in forecasts}


def _build_metrics(train: pd.DataFrame, test: pd.DataFrame, test_fc: dict[str, pd.DataFrame],
                   metrics: pd.DataFrame, annual: pd.DataFrame) -> dict:
    bu_check = bottom_up(test_fc["base"].drop(columns=TOTAL_KEY))
    actual_share = test.drop(columns=TOTAL_KEY).sum() / test[TOTAL_KEY].sum()
    country = annual[annual["region"] == TOTAL_LABEL].iloc[0].drop("region")
    post_break, full = ahp_proportions(train.loc[TD_START:]), ahp_proportions(train)
    return {
        "hw_params":      HW_PARAMS,
        "train_period":   [f"{train.index[0]:%Y-%m}", f"{train.index[-1]:%Y-%m}"],
        "test_period":    [f"{test.index[0]:%Y-%m}", f"{test.index[-1]:%Y-%m}"],
        "test":           _summarise_test(metrics, test_fc),
        "td_start":       TD_START,
        "proportions": {name: {
            "post_break": round(float(post_break[name]), 5),
            "full":       round(float(full[name]), 5),
            "test_share": round(float(actual_share[name]), 5),
        } for name in actual_share.index},
        "bu_hts_vs_numpy_max_abs": float((bu_check - test_fc["BU"]).abs().max().max()),
        "forecast_country": {k: int(v) for k, v in country.items()},
    }


def _print_summary(metrics_json: dict) -> None:
    print("\nSummary")
    for method, item in metrics_json["test"].items():
        print(f"  {METHOD_LABELS[method]}: country MAPE={item['country_mape']}% "
              f"regions mean MAPE={item['regions_mean_mape']}% coherence={item['coherence_max_abs']}")
    print(f"  BU scikit-hts vs S*b max abs diff: {metrics_json['bu_hts_vs_numpy_max_abs']:.2e}")
    print(f"  country forecast: {metrics_json['forecast_country']}")
    print("Output files:")
    for path in OUTPUT_FILES.values():
        if isinstance(path, Path) and path.exists():
            print(f"  [OK] {path}")


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    cumulative = load_births()
    monthly = to_monthly(cumulative)
    hierarchy = build_hierarchy(monthly)
    summary = describe_births(cumulative, monthly, hierarchy)
    _save_csv(_with_date(hierarchy), "births")
    _save_json(summary, "summary")
    _plot_country(hierarchy, summary)
    _plot_shares(summary)

    train, test = hierarchy.iloc[:-TEST_MONTHS], hierarchy.iloc[-TEST_MONTHS:]
    test_fc = forecast_hierarchy(train, TEST_MONTHS)
    metrics = forecast_metrics(test, test_fc)
    _save_csv(_long_table(test_fc, test), "test_forecasts")
    _save_csv(metrics.round(3).replace(TOTAL_KEY, TOTAL_LABEL), "test_metrics")
    _plot_country_forecast(hierarchy, {m: test_fc[m] for m in FINAL_METHODS},
                           "Прогноз на контрольній ділянці, країна", "test_country")
    _plot_region_grid(hierarchy, {m: test_fc[m] for m in FINAL_METHODS},
                      "Прогноз на контрольній ділянці за регіонами", "test_regions")
    _plot_mape(metrics, list(train.columns[1:]))

    final = forecast_hierarchy(hierarchy, HORIZON_MONTHS)
    annual = _annual_table(hierarchy, final)
    _save_csv(_long_table({m: final[m] for m in FINAL_METHODS}, None), "forecast")
    _save_csv(annual, "forecast_annual")
    _plot_country_forecast(hierarchy, {m: final[m] for m in FINAL_METHODS},
                           "Прогноз народжуваності країни на 2022-2023 роки", "forecast_country")
    _plot_region_grid(hierarchy, {m: final[m] for m in FINAL_METHODS},
                      "Прогноз народжуваності за регіонами на 2022-2023 роки", "forecast_regions")

    metrics_json = _build_metrics(train, test, test_fc, metrics, annual)
    _save_json(metrics_json, "metrics")
    _print_summary(metrics_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

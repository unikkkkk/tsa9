import collections
import collections.abc

import pandas as pd

from config import HW_PARAMS, TOTAL_KEY, TD_START
from hierarchy import ahp_proportions, top_down

collections.Iterable = collections.abc.Iterable
from hts import HTSRegressor


def fit_hts(history: pd.DataFrame, method: str, horizon: int) -> pd.DataFrame:
    nodes = {TOTAL_KEY: [c for c in history.columns if c != TOTAL_KEY]}
    model = HTSRegressor(model="holt_winters", revision_method=method, n_jobs=0, **HW_PARAMS)
    model = model.fit(df=history, nodes=nodes, disable_progressbar=True)
    predicted = model.predict(steps_ahead=horizon, disable_progressbar=True)
    dates = pd.date_range(history.index[-1], periods=horizon + 1, freq="MS")[1:]
    forecast = predicted.iloc[-horizon:].set_axis(dates)
    return forecast[history.columns]


def forecast_hierarchy(history: pd.DataFrame, horizon: int) -> dict[str, pd.DataFrame]:
    print(f"[INFO] Holt-Winters on {history.shape[1]} series, "
          f"{history.index[0]:%Y-%m}..{history.index[-1]:%Y-%m}, horizon {horizon}")
    base = fit_hts(history, "NONE", horizon)
    forecasts = {"base": base, "BU": fit_hts(history, "BU", horizon)}
    forecasts["TD"] = top_down(base[TOTAL_KEY], ahp_proportions(history.loc[TD_START:]))
    forecasts["TD_full"] = top_down(base[TOTAL_KEY], ahp_proportions(history))
    return forecasts

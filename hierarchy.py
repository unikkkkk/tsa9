import numpy as np
import pandas as pd

from config import TOTAL_KEY


def summing_matrix(n_bottom: int) -> np.ndarray:
    return np.vstack([np.ones((1, n_bottom)), np.eye(n_bottom)])


def bottom_up(bottom: pd.DataFrame) -> pd.DataFrame:
    values = bottom.to_numpy() @ summing_matrix(bottom.shape[1]).T
    return pd.DataFrame(values, index=bottom.index, columns=[TOTAL_KEY, *bottom.columns])


def ahp_proportions(history: pd.DataFrame) -> pd.Series:
    return history.drop(columns=TOTAL_KEY).div(history[TOTAL_KEY], axis=0).mean()


def top_down(total_forecast: pd.Series, props: pd.Series) -> pd.DataFrame:
    regions = pd.DataFrame(np.outer(total_forecast, props), index=total_forecast.index, columns=props.index)
    regions.insert(0, TOTAL_KEY, total_forecast)
    return regions


def coherence_error(forecast: pd.DataFrame) -> float:
    return float((forecast[TOTAL_KEY] - forecast.drop(columns=TOTAL_KEY).sum(axis=1)).abs().max())


def forecast_metrics(actual: pd.DataFrame, forecasts: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for method, forecast in forecasts.items():
        error = forecast[actual.columns] - actual
        for series in actual.columns:
            rows.append({
                "series": series,
                "method": method,
                "mape":   float((error[series].abs() / actual[series]).mean() * 100),
                "rmse":   float(np.sqrt((error[series] ** 2).mean())),
            })
    return pd.DataFrame(rows)

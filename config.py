from pathlib import Path

LAB_DIR    = Path(__file__).parent
DATA_DIR   = LAB_DIR / "data"
OUTPUT_DIR = LAB_DIR / "output"

BIRTH_FILE = DATA_DIR / "population_birth.xlsx"

INDICATOR     = "Кількість живонароджених"
REGION_COL    = "Територіальний розріз"
COUNTRY       = "Україна"
PERIODICITY   = "Місячна"
TOTAL_LABEL   = "Україна (25 регіонів)"
TOTAL_KEY     = "total"
FIRST_MONTH   = "2005-M01"
LAST_MONTH    = "2021-M12"
DROP_REGIONS  = ["Автономна Республіка Крим", "Севастополь"]
BREAK_YEAR    = 2014
BREAK_REGIONS = ["Донецька", "Луганська"]

HW_PARAMS = {
    "trend":            "add",
    "damped_trend":     True,
    "seasonal":         "mul",
    "seasonal_periods": 12,
}

TEST_MONTHS    = 24
HORIZON_MONTHS = 24
TD_START       = "2015-01"

OUTPUT_FILES = {
    "births":           OUTPUT_DIR / "01_births_monthly.csv",
    "summary":          OUTPUT_DIR / "02_data_summary.json",
    "country_chart":    OUTPUT_DIR / "03_country_series.png",
    "shares_chart":     OUTPUT_DIR / "04_regional_shares.png",
    "test_forecasts":   OUTPUT_DIR / "05_test_forecasts.csv",
    "test_metrics":     OUTPUT_DIR / "06_test_metrics.csv",
    "test_country":     OUTPUT_DIR / "07_test_country.png",
    "test_regions":     OUTPUT_DIR / "08_test_regions.png",
    "mape_chart":       OUTPUT_DIR / "09_regional_mape.png",
    "forecast":         OUTPUT_DIR / "10_forecast_monthly.csv",
    "forecast_annual":  OUTPUT_DIR / "11_forecast_annual.csv",
    "forecast_country": OUTPUT_DIR / "12_forecast_country.png",
    "forecast_regions": OUTPUT_DIR / "13_forecast_regions.png",
    "metrics":          OUTPUT_DIR / "14_metrics.json",
}

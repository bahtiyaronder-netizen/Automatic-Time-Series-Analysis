from dataclasses import dataclass
import warnings
import numpy as np
import pandas as pd

from .config import AnalysisConfig
from .data import prepare_series
from .diagnostics import stationarity_test, residual_diagnostics
from .arima import select_arima
from .volatility import select_volatility_model
from .forecasting import forecast_arima, forecast_volatility
from .reporting import print_report
from .visualization import plot_forecast


@dataclass
class AnalysisResult:
    series: pd.Series
    diagnostics: dict
    arima_table: pd.DataFrame
    arima_model: object
    volatility_table: pd.DataFrame
    volatility_model: object
    volatility_message: str
    volatility_errors: list
    forecasts: dict
    volatility_forecast: object
    best_arima_name: str
    best_volatility_name: str | None


def run_analysis(data, config: AnalysisConfig | None = None,
                 make_plot: bool = True, print_report: bool = True):
    """Run the complete modular workflow using the existing model rules."""
    config = config or AnalysisConfig()
    warnings.filterwarnings("ignore")

    series = prepare_series(data)
    adf = stationarity_test(series, config.alpha)

    arima_table, arima_model = select_arima(
        series, config.p_max, config.d_max, config.q_max
    )

    residuals = pd.Series(arima_model.resid).replace(
        [np.inf, -np.inf], np.nan
    ).dropna()
    residual = residual_diagnostics(residuals, config.alpha)

    volatility_output = select_volatility_model(
        residual["residuals"],
        residual["arch_pvalue"],
        config.arch_min_observations,
        config.alpha,
        config.garch_p_max,
        config.garch_q_max,
    )
    # The selector returns 3 items when gated out and 4 when estimation is attempted.
    if len(volatility_output) == 3:
        volatility_table, volatility_model, volatility_message = volatility_output
        volatility_errors = []
    else:
        volatility_table, volatility_model, volatility_message, volatility_errors = volatility_output

    forecasts = forecast_arima(arima_model, config.forecast_steps)
    volatility_forecast = forecast_volatility(volatility_model, config.forecast_steps)

    best_arima_name = str(arima_table.iloc[0]["Model"])
    best_volatility_name = (
        str(volatility_table.iloc[0]["Model"]) if not volatility_table.empty else None
    )

    result = AnalysisResult(
        series=series,
        diagnostics={"adf": adf, "residual": residual},
        arima_table=arima_table,
        arima_model=arima_model,
        volatility_table=volatility_table,
        volatility_model=volatility_model,
        volatility_message=volatility_message,
        volatility_errors=volatility_errors,
        forecasts=forecasts,
        volatility_forecast=volatility_forecast,
        best_arima_name=best_arima_name,
        best_volatility_name=best_volatility_name,
    )

    if print_report:
        from .reporting import print_report as render_report
        render_report(result)
    if make_plot:
        plot_forecast(series, forecasts["values"], forecasts["lower"], forecasts["upper"])

    return result

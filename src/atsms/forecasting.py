import numpy as np


def forecast_arima(model, steps: int):
    forecast_result = model.get_forecast(steps=steps)
    forecasts = np.asarray(forecast_result.predicted_mean)
    confidence = forecast_result.conf_int()
    lower = np.asarray(confidence.iloc[:, 0])
    upper = np.asarray(confidence.iloc[:, 1])
    return {
        "raw": forecast_result,
        "values": forecasts,
        "lower": lower,
        "upper": upper,
    }


def forecast_volatility(model, steps: int):
    if model is None:
        return None
    forecast_result = model.forecast(horizon=steps)
    variance = forecast_result.variance.iloc[-1].values
    conditional_std = np.sqrt(variance) / 100
    return {
        "raw": forecast_result,
        "variance": variance,
        "conditional_std": conditional_std,
    }

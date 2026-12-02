import numpy as np
import matplotlib.pyplot as plt


def plot_forecast(series, forecasts, lower, upper):
    n = len(series)
    steps = len(forecasts)
    x_actual = np.arange(1, n + 1)
    x_forecast = np.arange(n + 1, n + steps + 1)

    plt.figure(figsize=(13, 7))
    plt.plot(x_actual, series.values, marker="o", linewidth=2, label="Gerçek değerler")
    plt.plot(x_forecast, forecasts, marker="s", linestyle="--", linewidth=2, label="ARIMA tahmini")
    plt.fill_between(x_forecast, lower, upper, alpha=0.2, label="Tahmin güven aralığı")
    plt.axvline(n, linestyle=":", label="Tahmin başlangıcı")
    plt.title("Otomatik ARIMA - ARCH - GARCH Analiz Sistemi", fontsize=13)
    plt.xlabel("Dönem")
    plt.ylabel("Değer")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

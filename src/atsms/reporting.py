import numpy as np


def print_report(result):
    series = result.series
    print("\n" + "=" * 65)
    print("OTOMATİK ZAMAN SERİSİ ANALİZ SİSTEMİ")
    print("=" * 65)
    print("Gözlem sayısı:", len(series))
    print("Ortalama:", round(series.mean(), 4))
    print("Standart sapma:", round(series.std(), 4))
    print("Minimum:", round(series.min(), 4))
    print("Maksimum:", round(series.max(), 4))

    if len(series) < 50:
        print("\nUYARI: Gözlem sayısı düşük.")
        print("Model sonuçları keşifsel olarak değerlendirilmelidir.")

    print("\n" + "=" * 65)
    print("DURAĞANLIK ANALİZİ")
    print("=" * 65)
    adf = result.diagnostics["adf"]
    if np.isfinite(adf["adf_pvalue"]):
        print("ADF istatistiği:", round(adf["adf_statistic"], 5))
        print("ADF p-değeri:", round(adf["adf_pvalue"], 5))
    print(adf["message"])

    print("\n" + "=" * 65)
    print("ARIMA MODEL KARŞILAŞTIRMASI")
    print("=" * 65)
    best = result.arima_table.iloc[0]
    print("EN İYİ ARIMA MODELİ")
    print("Model:", best["Model"])
    print("AIC:", round(best["AIC"], 4))
    print("BIC:", round(best["BIC"], 4))
    print("\nİlk 5 ARIMA modeli:")
    print(result.arima_table[["Model", "AIC", "BIC"]].head(5).to_string(index=False))

    print("\n" + "=" * 65)
    print("ARIMA ARTIK ANALİZİ")
    print("=" * 65)
    diag = result.diagnostics["residual"]
    if np.isfinite(diag["arch_pvalue"]):
        print("ARCH-LM p-değeri:", round(diag["arch_pvalue"], 6))
    print(diag["arch_message"])
    if np.isfinite(diag["ljung_box_pvalue"]):
        print("Ljung-Box p-değeri:", round(diag["ljung_box_pvalue"], 6))
    if diag["ljung_box_message"]:
        print(diag["ljung_box_message"])

    print("\n" + "=" * 65)
    print("ARCH / GARCH ANALİZİ")
    print("=" * 65)
    if result.volatility_table.empty:
        print(result.volatility_message)
    else:
        print("EN İYİ VOLATİLİTE MODELİ")
        print(result.volatility_message)
        print(result.volatility_table[["Model", "AIC", "BIC"]].to_string(index=False))
    for error in result.volatility_errors:
        print(error)

    print("\n" + "=" * 65)
    print("GELECEK DÖNEM TAHMİNİ")
    print("=" * 65)
    for i, value in enumerate(result.forecasts["values"]):
        print(f"\n{i + 1}. dönem tahmini:")
        print("Tahmin:", round(value, 4))
        print("Alt güven sınırı:", round(result.forecasts["lower"][i], 4))
        print("Üst güven sınırı:", round(result.forecasts["upper"][i], 4))

    if result.volatility_forecast is not None:
        print("\n" + "=" * 65)
        print("GELECEK DÖNEM VOLATİLİTE TAHMİNİ")
        print("=" * 65)
        for i, value in enumerate(result.volatility_forecast["conditional_std"]):
            print(f"{i + 1}. dönem koşullu standart sapma:", round(value, 6))

    print("\n" + "=" * 65)
    print("OTOMATİK ANALİZ SONUÇ RAPORU")
    print("=" * 65)
    print("Toplam gözlem:", len(series))
    print("En iyi ARIMA:", result.best_arima_name)
    if result.best_volatility_name:
        print("En iyi volatilite modeli:", result.best_volatility_name)
        print("Modelleme yaklaşımı:", result.best_arima_name, "+", result.best_volatility_name)
    else:
        print("Volatilite modeli: Kullanılmadı")
        print("Modelleme yaklaşımı:", result.best_arima_name)
    print("Son gözlem:", round(series.iloc[-1], 4))
    print("Bir sonraki dönem:", round(result.forecasts["values"][0], 4))
    print("\n" + "=" * 65)
    print("ANALİZ TAMAMLANDI")
    print("=" * 65)

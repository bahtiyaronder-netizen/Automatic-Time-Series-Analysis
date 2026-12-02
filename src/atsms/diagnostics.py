import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.diagnostic import het_arch, acorr_ljungbox


def stationarity_test(series: pd.Series, alpha: float):
    result = {
        "adf_statistic": np.nan,
        "adf_pvalue": np.nan,
        "message": None,
        "raw": None,
    }
    try:
        if len(series) >= 10:
            raw = adfuller(series, autolag="AIC")
            pvalue = raw[1]
            result.update({
                "adf_statistic": float(raw[0]),
                "adf_pvalue": float(pvalue),
                "message": "Seri durağandır." if pvalue < alpha else "Seri düzeyinde durağan değildir.",
                "raw": raw,
            })
        else:
            result["message"] = "ADF testi için gözlem sayısı yetersiz."
    except Exception as exc:
        result["message"] = f"ADF testi gerçekleştirilemedi: {exc}"
    return result


def residual_diagnostics(residuals: pd.Series, alpha: float):
    residuals = pd.Series(residuals).replace([np.inf, -np.inf], np.nan).dropna()
    result = {
        "residuals": residuals,
        "arch_pvalue": np.nan,
        "ljung_box_pvalue": np.nan,
        "arch_message": None,
        "ljung_box_message": None,
    }

    if len(residuals) >= 10:
        try:
            lag = min(5, max(1, len(residuals) // 5))
            arch_test = het_arch(residuals, nlags=lag)
            pvalue = float(arch_test[1])
            result["arch_pvalue"] = pvalue
            result["arch_message"] = (
                "ARCH etkisi tespit edildi." if pvalue < alpha
                else "Anlamlı ARCH etkisi tespit edilmedi."
            )
        except Exception as exc:
            result["arch_message"] = f"ARCH-LM testi gerçekleştirilemedi: {exc}"
    else:
        result["arch_message"] = "ARCH-LM testi için yeterli artık gözlemi bulunmuyor."

    if len(residuals) >= 10:
        try:
            lag = min(5, max(1, len(residuals) // 5))
            lb = acorr_ljungbox(residuals, lags=[lag], return_df=True)
            pvalue = float(lb["lb_pvalue"].iloc[0])
            result["ljung_box_pvalue"] = pvalue
            result["ljung_box_message"] = (
                "Artıklarda otokorelasyon bulunuyor." if pvalue < alpha
                else "Artıklarda anlamlı otokorelasyon tespit edilmedi."
            )
        except Exception:
            # The original notebook silently ignored Ljung-Box exceptions.
            pass

    return result

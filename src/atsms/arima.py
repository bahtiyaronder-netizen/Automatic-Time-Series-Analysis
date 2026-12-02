import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA


def select_arima(series: pd.Series, p_max: int, d_max: int, q_max: int):
    results = []

    for p in range(p_max + 1):
        for d in range(d_max + 1):
            for q in range(q_max + 1):
                if p == 0 and d == 0 and q == 0:
                    continue
                try:
                    trend = "n" if d > 0 else "c"
                    model = ARIMA(
                        series,
                        order=(p, d, q),
                        trend=trend,
                        enforce_stationarity=False,
                        enforce_invertibility=False,
                    )
                    fitted = model.fit()
                    if not np.isfinite(fitted.aic):
                        continue
                    results.append({
                        "Model": f"ARIMA({p},{d},{q})",
                        "p": p,
                        "d": d,
                        "q": q,
                        "AIC": fitted.aic,
                        "BIC": fitted.bic,
                        "Sonuc": fitted,
                    })
                except Exception:
                    # Candidate failures were skipped in the original notebook.
                    continue

    if not results:
        raise RuntimeError("Hiçbir ARIMA modeli başarılı şekilde oluşturulamadı.")

    table = pd.DataFrame(results).sort_values("AIC").reset_index(drop=True)
    return table, table.iloc[0]["Sonuc"]

import numpy as np
import pandas as pd
from arch import arch_model


def select_volatility_model(residuals: pd.Series, arch_pvalue: float,
                            min_observations: int, alpha: float,
                            p_max: int, q_max: int):
    results = []
    selected_model = None
    table = pd.DataFrame()

    if not (
        np.isfinite(arch_pvalue)
        and arch_pvalue < alpha
        and len(residuals) >= min_observations
    ):
        return table, selected_model, "ARCH/GARCH modeli kullanılmayacak."

    candidates = []
    for p in range(1, p_max + 1):
        candidates.append({"isim": f"ARCH({p})", "vol": "ARCH", "p": p, "q": 0})

    for p in range(1, p_max + 1):
        for q in range(1, q_max + 1):
            candidates.append({"isim": f"GARCH({p},{q})", "vol": "GARCH", "p": p, "q": q})

    errors = []
    for settings in candidates:
        try:
            model = arch_model(
                residuals * 100,
                mean="Zero",
                vol=settings["vol"],
                p=settings["p"],
                q=settings["q"],
                dist="t",
                rescale=False,
            )
            fitted = model.fit(disp="off", show_warning=False)
            if not np.isfinite(fitted.aic):
                continue
            results.append({
                "Model": settings["isim"],
                "AIC": fitted.aic,
                "BIC": fitted.bic,
                "Sonuc": fitted,
            })
        except Exception as exc:
            errors.append(f'{settings["isim"]} başarısız: {str(exc)[:120]}')

    if results:
        table = pd.DataFrame(results).sort_values("AIC").reset_index(drop=True)
        selected_model = table.iloc[0]["Sonuc"]
        message = f'En iyi volatilite modeli: {table.iloc[0]["Model"]}'
    else:
        message = "Uygun ARCH/GARCH modeli oluşturulamadı."

    return table, selected_model, message, errors

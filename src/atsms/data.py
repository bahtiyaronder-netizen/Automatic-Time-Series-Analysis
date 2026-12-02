from pathlib import Path

import numpy as np
import pandas as pd
def parse_date_column(values):
    """
    Tarih sütunlarını güvenli biçimde dönüştürür.
    2006, 2007 gibi sayısal yılları doğru tarihe çevirir.
    """

    numeric_values = pd.to_numeric(values, errors="coerce")

    valid_numeric = numeric_values.dropna()

    if (
        len(valid_numeric) > 0
        and valid_numeric.between(1000, 9999).all()
        and (valid_numeric % 1 == 0).all()
    ):
        return pd.to_datetime(
            numeric_values.astype("Int64").astype(str),
            format="%Y",
            errors="coerce"
        )

    return pd.to_datetime(
        values,
        errors="coerce"
    )


# ============================================================
# 1. EXCEL VERİSİ OKUMA
# ============================================================

def load_excel(file_path, sheet_name=0):
    """
    Excel dosyasını okur ve DataFrame olarak döndürür.
    """

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Excel dosyası bulunamadı: {file_path}"
        )

    if file_path.suffix.lower() not in [".xlsx", ".xls"]:
        raise ValueError(
            "Desteklenmeyen dosya formatı. Excel dosyası kullanın."
        )

    try:
        data = pd.read_excel(
            file_path,
            sheet_name=sheet_name
        )

    except Exception as error:
        raise ValueError(
            f"Excel dosyası okunamadı: {error}"
        ) from error

    if data.empty:
        raise ValueError("Excel dosyası boş.")

    return data


# ============================================================
# 2. DEĞİŞKENLERİ LİSTELEME
# ============================================================

def get_available_columns(data):
    """
    Excel dosyasındaki sütun isimlerini listeler.
    """

    if not isinstance(data, pd.DataFrame):
        raise TypeError("Girdi bir pandas DataFrame olmalıdır.")

    return list(data.columns)


# ============================================================
# 3. VERİ DOĞRULAMA VE GÖZLEM RAPORU
# ============================================================

def validate_time_series_data(
    data,
    value_column,
    date_column=None
):
    """
    Tarih ve sayısal değişkenleri kontrol eder.

    Eksik değerleri, sayısal olmayan değerleri,
    geçersiz tarihleri ve tekrarlanan tarihleri raporlar.
    """

    if not isinstance(data, pd.DataFrame):
        raise TypeError("Veri bir DataFrame olmalıdır.")

    if value_column not in data.columns:
        raise ValueError(
            f"'{value_column}' sütunu veri setinde bulunamadı."
        )

    if date_column is not None and date_column not in data.columns:
        raise ValueError(
            f"'{date_column}' tarih sütunu bulunamadı."
        )

    numeric_values = pd.to_numeric(
        data[value_column],
        errors="coerce"
    )

    numeric_values = numeric_values.replace(
        [np.inf, -np.inf],
        np.nan
    )

    missing_numeric = int(numeric_values.isna().sum())

    invalid_numeric = int(
        (
            data[value_column].notna()
            & numeric_values.isna()
        ).sum()
    )

    report = {
        "total_observations": int(len(data)),
        "valid_numeric_observations": int(numeric_values.notna().sum()),
        "missing_numeric_values": missing_numeric,
        "invalid_numeric_values": invalid_numeric,
        "date_column": date_column,
        "value_column": value_column,
        "invalid_dates": 0,
        "duplicate_dates": 0,
    }

    if date_column is not None:
        dates = parse_date_column(data[date_column])

        report["invalid_dates"] = int(dates.isna().sum())

        valid_dates = dates.dropna()

        report["duplicate_dates"] = int(
            valid_dates.duplicated().sum()
        )

    report["valid_observations_after_cleaning"] = int(
        (
            numeric_values.notna()
            & (
                dates.notna()
                if date_column is not None
                else True
            )
        ).sum()
    )

    return report


# ============================================================
# 4. EXCEL VERİSİNDEN ZAMAN SERİSİ OLUŞTURMA
# ============================================================

def prepare_excel_series(
    data,
    value_column,
    date_column=None,
    duplicate_policy="raise"
):
    """
    Excel DataFrame içerisinden analize hazır zaman serisi üretir.

    Tarih sütunu verilirse tarihleri indeks olarak kullanır.
    Sayısal olmayan ve eksik gözlemleri temizler.
    """

    if not isinstance(data, pd.DataFrame):
        raise TypeError("Veri bir DataFrame olmalıdır.")

    if value_column not in data.columns:
        raise ValueError(
            f"'{value_column}' sütunu bulunamadı."
        )

    clean_data = data.copy()

    clean_data[value_column] = pd.to_numeric(
        clean_data[value_column],
        errors="coerce"
    )

    clean_data[value_column] = clean_data[
        value_column
    ].replace(
        [np.inf, -np.inf],
        np.nan
    )

    clean_data = clean_data.dropna(
        subset=[value_column]
    )

    if date_column is not None:

        if date_column not in clean_data.columns:
            raise ValueError(
                f"'{date_column}' sütunu bulunamadı."
            )

        clean_data[date_column] = parse_date_column(
            clean_data[date_column]
        )

        clean_data = clean_data.dropna(
            subset=[date_column]
        )

        clean_data = clean_data.sort_values(
            date_column
        )

        if duplicate_policy not in [
            "raise", "first", "last", "mean", "sum"
        ]:
            raise ValueError(
                "Geçersiz duplicate_policy. "
                "'raise', 'first', 'last', 'mean' "
                "veya 'sum' kullanın."
            )

        if clean_data[date_column].duplicated().any():

            if duplicate_policy == "raise":
                raise ValueError(
                    "Tekrarlanan tarihler bulundu. "
                    "İşleme devam etmek için "
                    "duplicate_policy belirleyin."
                )

            elif duplicate_policy == "first":
                clean_data = clean_data.drop_duplicates(
                    subset=[date_column],
                    keep="first"
                )

            elif duplicate_policy == "last":
                clean_data = clean_data.drop_duplicates(
                    subset=[date_column],
                    keep="last"
                )

            elif duplicate_policy == "mean":
                clean_data = clean_data.groupby(
                    date_column,
                    as_index=False
                )[value_column].mean()

            elif duplicate_policy == "sum":
                clean_data = clean_data.groupby(
                    date_column,
                    as_index=False
                )[value_column].sum()

        clean_data = clean_data.sort_values(
            date_column
        )

        series = pd.Series(
            clean_data[value_column].values,
            index=clean_data[date_column],
            name=value_column,
            dtype=float
        )

    else:

        series = pd.Series(
            clean_data[value_column].values,
            name=value_column,
            dtype=float
        )

    return prepare_series(series)
# ============================================================
# 5. MEVCUT ANALİZ SERİSİ HAZIRLAMA FONKSİYONU
# ============================================================

def prepare_series(data) -> pd.Series:
    """
    Mevcut analiz sisteminin veri hazırlama kurallarını korur.
    """

    series = pd.Series(data, dtype=float)

    series = series.replace(
        [np.inf, -np.inf],
        np.nan
    ).dropna()

    if len(series) < 6:
        raise ValueError(
            "En az 6 geçerli gözlem gereklidir."
        )

    if series.nunique() < 3:
        raise ValueError(
            "Veri setinde yeterli değişkenlik bulunmuyor."
        )

    return series


# ============================================================
# 6. TANIMLAYICI İSTATİSTİKLER
# ============================================================

def describe_series(series: pd.Series) -> dict:
    """
    Zaman serisinin temel tanımlayıcı istatistiklerini hesaplar.
    """

    return {
        "n": int(len(series)),
        "mean": float(series.mean()),
        "std": float(series.std()),
        "min": float(series.min()),
        "max": float(series.max()),
    }
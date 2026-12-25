# core/cleaning.py
import logging
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

NUMERIC_COLS = ["age", "bmi", "HbA1c_level", "blood_glucose_level"]
CATEGORICAL_COLS = ["gender", "smoking_history"]
BINARY_COLS = ["hypertension", "heart_disease"]
TARGET = "diabetes"


class BaseProcessor:
    """Parent class: har processor ke paas report aur logging hoti hai.
    Cleaner aur Preprocessor isay inherit karte hain (INHERITANCE)."""

    def __init__(self):
        self.report = {}

    def _record(self, key, value):
        self.report[key] = value
        logger.info("%s -> %s", key, value)


class Cleaner(BaseProcessor):
    """Rows saaf karta hai: types, missing, duplicates, outliers.
    Yeh sab rows par kaam karta hai aur data ke statistics seekhta nahi,
    is liye split se pehle chalana safe hai."""

    def __init__(self, df):
        super().__init__()
        self.df = df.copy()

    def fix_types(self):
        for col in CATEGORICAL_COLS:
            self.df[col] = self.df[col].astype(str).str.strip().str.lower()
        for col in BINARY_COLS + [TARGET]:
            self.df[col] = pd.to_numeric(self.df[col], errors="coerce")
        for col in NUMERIC_COLS:
            self.df[col] = pd.to_numeric(self.df[col], errors="coerce")
        return self

    def handle_missing(self):
        # "no info" asal mein chhupi hui missing value hai
        self.df["smoking_history"] = self.df["smoking_history"].replace(
            {"no info": np.nan, "nan": np.nan, "": np.nan}
        )
        hidden = int(self.df["smoking_history"].isna().sum())
        self._record("smoking_no_info_found", hidden)

        # 36% rows ko drop nahi kar sakte, is liye apni category bana dete hain
        self.df["smoking_history"] = self.df["smoking_history"].fillna("unknown")

        # Numeric columns mein NaN ho (user ki upload ki hui file) to median se bharo
        for col in NUMERIC_COLS:
            n = int(self.df[col].isna().sum())
            if n:
                self.df[col] = self.df[col].fillna(self.df[col].median())
                self._record(f"{col}_filled_with_median", n)

        # Target ya binary columns mein NaN ho to woh rows hata do
        before = len(self.df)
        self.df = self.df.dropna(subset=BINARY_COLS + [TARGET])
        self._record("rows_dropped_missing_target", before - len(self.df))
        for col in BINARY_COLS + [TARGET]:
            self.df[col] = self.df[col].astype(int)
        return self

    def remove_duplicates(self):
        before = len(self.df)
        self.df = self.df.drop_duplicates().reset_index(drop=True)
        self._record("duplicates_removed", before - len(self.df))
        return self

    def cap_outliers(self, columns=("bmi",), factor=1.5):
        """IQR method: bahar wali values ko sarhad par 'clip' kar dete hain."""
        for col in columns:
            q1, q3 = self.df[col].quantile([0.25, 0.75])
            iqr = q3 - q1
            low, high = q1 - factor * iqr, q3 + factor * iqr
            n = int(((self.df[col] < low) | (self.df[col] > high)).sum())
            self.df[col] = self.df[col].clip(low, high)
            self._record(f"{col}_outliers_capped", n)
        return self

    def run(self):
        """Poora cleaning chain."""
        return (self.fix_types().handle_missing()
                .remove_duplicates().cap_outliers().df)


class Preprocessor(BaseProcessor):
    """Scaling + encoding. Pehle fit(train) phir transform(train/test).
    Isi tarah DATA LEAKAGE se bachte hain."""

    def __init__(self):
        super().__init__()
        self.means_ = None
        self.stds_ = None
        self.categories_ = {}

    def fit(self, df):
        self.means_ = df[NUMERIC_COLS].mean()
        self.stds_ = df[NUMERIC_COLS].std().replace(0, 1)
        self.categories_ = {c: sorted(df[c].unique()) for c in CATEGORICAL_COLS}
        return self

    def transform(self, df):
        if self.means_ is None:
            raise RuntimeError("Pehle fit() chalayein.")
        out = df.copy()
        # Scaling (z-score): (x - mean) / std, train ke mean/std se
        out[NUMERIC_COLS] = (out[NUMERIC_COLS] - self.means_) / self.stds_
        # One-hot encoding: train ki categories se
        for col, cats in self.categories_.items():
            for cat in cats:
                out[f"{col}_{cat}"] = (out[col] == cat).astype(int)
            out = out.drop(columns=col)
        return out

    def fit_transform(self, df):
        return self.fit(df).transform(df)
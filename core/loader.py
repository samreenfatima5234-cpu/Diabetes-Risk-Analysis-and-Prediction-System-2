# core/loader.py
import logging
import pandas as pd

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = [
    "gender", "age", "hypertension", "heart_disease",
    "smoking_history", "bmi", "HbA1c_level",
    "blood_glucose_level", "diabetes",
]


class DataLoadError(Exception):
    """Apna custom error: loading ke masail ke liye."""


class DataLoader:
    def __init__(self, required_columns=None):
        self.required_columns = required_columns or REQUIRED_COLUMNS

    def load_csv(self, source):
        """source: file ka path ya Streamlit ka uploaded file."""
        name = getattr(source, "name", str(source))

        # 1. File type check
        if not name.lower().endswith(".csv"):
            raise DataLoadError("Sirf .csv file allowed hai.")

        # 2. File parhna (errors handle karte hue)
        try:
            df = pd.read_csv(source)
        except FileNotFoundError:
            raise DataLoadError(f"File nahi mili: {name}")
        except pd.errors.EmptyDataError:
            raise DataLoadError("File bilkul khali hai.")

        # 3. Content validate karna
        self.validate(df)
        logger.info("Loaded %s: %d rows, %d columns", name, *df.shape)
        return df

    def validate(self, df):
        if df.empty:
            raise DataLoadError("File mein koi data rows nahi hain.")
        missing = [c for c in self.required_columns if c not in df.columns]
        if missing:
            raise DataLoadError(f"Zaroori columns gayab hain: {missing}")
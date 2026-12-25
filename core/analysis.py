import logging
import pandas as pd

from core.cleaning import BaseProcessor, NUMERIC_COLS, BINARY_COLS, TARGET

logger = logging.getLogger(__name__)


class Analyzer(BaseProcessor):
    """Data ke baare mein sawalon ke jawab: stats, correlation, outliers.
    BaseProcessor se inherit karta hai (wohi report + logging)."""

    def __init__(self, df):
        super().__init__()
        self.df = df

    def describe(self):
        """Descriptive statistics: count, mean, std, min, quartiles, max."""
        stats = self.df[NUMERIC_COLS].describe().T
        stats["median"] = self.df[NUMERIC_COLS].median()
        return stats.round(2)

    def correlation(self):
        """Numeric + binary columns ka correlation matrix."""
        cols = NUMERIC_COLS + BINARY_COLS + [TARGET]
        return self.df[cols].corr().round(3)

    def target_correlation(self):
        """Har feature ka target (diabetes) se rishta, sab se mazboot pehle."""
        corr = self.correlation()[TARGET].drop(TARGET)
        return corr.reindex(corr.abs().sort_values(ascending=False).index)

    def detect_outliers(self, factor=1.5):
        """IQR method se har numeric column ke outliers ginta hai."""
        rows = []
        for col in NUMERIC_COLS:
            q1, q3 = self.df[col].quantile([0.25, 0.75])
            iqr = q3 - q1
            low, high = q1 - factor * iqr, q3 + factor * iqr
            n = int(((self.df[col] < low) | (self.df[col] > high)).sum())
            rows.append({
                "column": col,
                "lower_bound": round(low, 2),
                "upper_bound": round(high, 2),
                "outliers": n,
                "percent": round(100 * n / len(self.df), 2),
            })
        result = pd.DataFrame(rows).set_index("column")
        self._record("total_outliers_found", int(result["outliers"].sum()))
        return result

    def class_balance(self):
        """Target ki taqseem: kitne % rows mein diabetes hai."""
        counts = self.df[TARGET].value_counts()
        percent = (100 * counts / len(self.df)).round(2)
        return pd.DataFrame({"count": counts, "percent": percent})

    def rate_by_group(self, column):
        """Kisi bhi category column mein diabetes ka %, jaise smoking_history."""
        return (self.df.groupby(column)[TARGET].mean() * 100).round(2).sort_values(ascending=False)

    def mean_by_target(self):
        """Diabetes wale aur bina diabetes walon ka average."""
        return self.df.groupby(TARGET)[NUMERIC_COLS].mean().round(2)
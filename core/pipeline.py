import json
import logging
from pathlib import Path

from core.loader import DataLoader
from core.cleaning import Cleaner
from core.analysis import Analyzer
from core.model import ModelTrainer

logger = logging.getLogger(__name__)


def setup_logging(log_file="reports/app.log"):
    """Logging screen par bhi aur file mein bhi."""
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(log_file, encoding="utf-8")],
        force=True,
    )


# ---------- Alag alag reusable functions (har step ek function) ----------

def load_data(source):
    """Step 1: load + validate."""
    return DataLoader().load_csv(source)


def clean_data(raw_df):
    """Step 2: clean. Saaf data aur cleaning report wapis karta hai."""
    cleaner = Cleaner(raw_df)
    clean_df = cleaner.run()
    return clean_df, cleaner.report


def analyze_data(raw_df, clean_df):
    """Step 3: analyze. Sab nateeje ek dictionary mein."""
    return {
        "outliers_raw": Analyzer(raw_df).detect_outliers(),
        "describe": Analyzer(clean_df).describe(),
        "correlation": Analyzer(clean_df).correlation(),
        "target_correlation": Analyzer(clean_df).target_correlation(),
        "class_balance": Analyzer(clean_df).class_balance(),
        "mean_by_target": Analyzer(clean_df).mean_by_target(),
    }


def train_model(clean_df, balanced=True, test_size=0.2):
    """Step 4: split + transform (Preprocessor) + train + evaluate.
    Transform wala hissa ModelTrainer ke andar hai, sirf train par fit hota hai."""
    trainer = ModelTrainer(clean_df, test_size=test_size, balanced=balanced)
    trainer.run()
    return trainer


def save_outputs(clean_df, summary, out_dir="reports"):
    """Step 5: saaf data (CSV) aur summary report (JSON) save karna."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "cleaned_data.csv"
    json_path = out / "summary.json"
    clean_df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Saved %s and %s", csv_path, json_path)
    return csv_path, json_path


# ---------- Class jo sab ko jorti hai (COMPOSITION) ----------

class Pipeline:
    """load -> clean -> analyze -> train -> save, ek hi call mein."""

    def __init__(self, source, out_dir="reports", balanced=True, test_size=0.2):
        self.source = source
        self.out_dir = out_dir
        self.balanced = balanced
        self.test_size = test_size
        self.raw_df = None
        self.clean_df = None
        self.cleaning_report = None
        self.analysis = None
        self.trainer = None
        self.summary = None

    def run(self, save=True):
        try:
            self.raw_df = load_data(self.source)
            self.clean_df, self.cleaning_report = clean_data(self.raw_df)
            self.analysis = analyze_data(self.raw_df, self.clean_df)
            self.trainer = train_model(self.clean_df, self.balanced, self.test_size)
            self.summary = self._build_summary()
            if save:
                save_outputs(self.clean_df, self.summary, self.out_dir)
            logger.info("Pipeline mukammal.")
            return self
        except Exception:
            logger.exception("Pipeline fail ho gayi")
            raise

    def _build_summary(self):
        return {
            "rows_before_cleaning": int(len(self.raw_df)),
            "rows_after_cleaning": int(len(self.clean_df)),
            "cleaning_report": self.cleaning_report,
            "model": "LogisticRegression",
            "balanced": self.balanced,
            "test_size": self.test_size,
            "metrics": self.trainer.metrics,
            "confusion_matrix [[TN, FP], [FN, TP]]": self.trainer.confusion.tolist(),
            "top_correlations_with_diabetes":
                {k: float(v) for k, v in self.analysis["target_correlation"].items()},
        }
import logging
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)

from core.cleaning import Preprocessor, BaseProcessor, TARGET

logger = logging.getLogger(__name__)


class ModelTrainer(BaseProcessor):
    """Split -> preprocess (sirf train par fit) -> train -> evaluate -> predict."""

    def __init__(self, df, test_size=0.2, random_state=42, balanced=True):
        super().__init__()
        self.df = df
        self.test_size = test_size
        self.random_state = random_state
        # balanced=True: chhoti class (diabetes) ko zyada ahmiyat deta hai
        self.model = LogisticRegression(
            max_iter=1000,
            class_weight="balanced" if balanced else None,
        )
        self.preprocessor = Preprocessor()   # COMPOSITION: trainer ke andar preprocessor
        self.feature_names = None
        self.metrics = {}
        self.confusion = None

    def split(self):
        X = self.df.drop(columns=TARGET)
        y = self.df[TARGET]
        # stratify=y: train aur test dono mein diabetes ka % barabar rahe
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=self.test_size,
            random_state=self.random_state, stratify=y,
        )
        self._record("train_rows", len(self.X_train))
        self._record("test_rows", len(self.X_test))
        return self

    def train(self):
        # LEAKAGE SE BACHAO: scaler/encoder sirf TRAIN se seekhte hain
        X_train_ready = self.preprocessor.fit_transform(self.X_train)
        self.feature_names = X_train_ready.columns.tolist()
        self.model.fit(X_train_ready, self.y_train)
        return self

    def evaluate(self):
        X_test_ready = self.preprocessor.transform(self.X_test)
        pred = self.model.predict(X_test_ready)
        self.metrics = {
            "accuracy": round(accuracy_score(self.y_test, pred), 4),
            "precision": round(precision_score(self.y_test, pred), 4),
            "recall": round(recall_score(self.y_test, pred), 4),
            "f1": round(f1_score(self.y_test, pred), 4),
            # baseline: agar model hamesha "diabetes nahi" kahe
            "baseline_accuracy": round(float(1 - self.y_test.mean()), 4),
        }
        self.confusion = confusion_matrix(self.y_test, pred)
        self._record("metrics", self.metrics)
        return self.metrics

    def run(self):
        self.split().train()
        return self.evaluate()

    def predict_one(self, patient: dict):
        """Ek mareez ki maloomat (dict) se diabetes ka imkaan (probability)."""
        row = pd.DataFrame([patient])
        for col in ("gender", "smoking_history"):
            row[col] = row[col].astype(str).str.strip().str.lower()
        ready = self.preprocessor.transform(row)
        ready = ready.reindex(columns=self.feature_names, fill_value=0)
        proba = float(self.model.predict_proba(ready)[0, 1])
        return {"prediction": int(proba >= 0.5), "probability": round(proba, 4)}

    def feature_importance(self):
        """Logistic regression ke coefficients: bara number = zyada asar."""
        coefs = pd.Series(self.model.coef_[0], index=self.feature_names)
        return coefs.reindex(coefs.abs().sort_values(ascending=False).index).round(3)
import logging
import pandas as pd
from core.loader import DataLoader
from core.cleaning import Cleaner
from core.analysis import Analyzer

logging.basicConfig(level=logging.INFO)
pd.set_option("display.width", 150)

raw = DataLoader().load_csv("data/diabetes_prediction_dataset.csv")
clean = Cleaner(raw).run()

print("\n--- Outliers (RAW data par, cleaning se pehle) ---")
print(Analyzer(raw).detect_outliers())

a = Analyzer(clean)
print("\n--- Descriptive stats ---")
print(a.describe())
print("\n--- Target se correlation ---")
print(a.target_correlation())
print("\n--- Class balance ---")
print(a.class_balance())
print("\n--- Smoking ke hisab se diabetes % ---")
print(a.rate_by_group("smoking_history"))
print("\n--- Average: diabetes (1) vs nahi (0) ---")
print(a.mean_by_target())
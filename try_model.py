import logging
import pandas as pd
from core.loader import DataLoader
from core.cleaning import Cleaner
from core.model import ModelTrainer

logging.basicConfig(level=logging.WARNING)
pd.set_option("display.width", 150)

raw = DataLoader().load_csv("data/diabetes_prediction_dataset.csv")
clean = Cleaner(raw).run()

for balanced in (False, True):
    print(f"\n===== balanced = {balanced} =====")
    t = ModelTrainer(clean, balanced=balanced)
    print(t.run())
    print("Confusion matrix [[TN, FP], [FN, TP]]:")
    print(t.confusion)

print("\n--- Features ka asar (balanced model) ---")
print(t.feature_importance())

print("\n--- Ek mareez ki prediction ---")
patient = {"gender": "Female", "age": 60.0, "hypertension": 1, "heart_disease": 0,
           "smoking_history": "former", "bmi": 32.0,
           "HbA1c_level": 7.5, "blood_glucose_level": 200}
print(t.predict_one(patient))
from core.pipeline import Pipeline, setup_logging

setup_logging()
p = Pipeline("data/diabetes_prediction_dataset.csv").run()

print("\nSummary keys:", list(p.summary.keys()))
print("Metrics:", p.summary["metrics"])
print("Ek mareez:", p.trainer.predict_one({
    "gender": "Male", "age": 25.0, "hypertension": 0, "heart_disease": 0,
    "smoking_history": "never", "bmi": 22.0,
    "HbA1c_level": 5.0, "blood_glucose_level": 100}))
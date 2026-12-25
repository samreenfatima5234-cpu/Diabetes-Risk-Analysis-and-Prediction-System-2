import logging
from core.loader import DataLoader
from core.cleaning import Cleaner, Preprocessor

logging.basicConfig(level=logging.INFO)

df = DataLoader().load_csv("data/diabetes_prediction_dataset.csv")
print("Pehle:", df.shape)

cleaner = Cleaner(df)
clean_df = cleaner.run()
print("Baad mein:", clean_df.shape)
print("Report:", cleaner.report)
print(clean_df["smoking_history"].value_counts())
print("BMI max ab:", clean_df["bmi"].max())

# Preprocessor ka chhota demo (asli split model wale step mein hoga)
train = clean_df.iloc[:80000]
test = clean_df.iloc[80000:]
prep = Preprocessor()
train_ready = prep.fit_transform(train)
test_ready = prep.transform(test)
print(train_ready.columns.tolist())
print(train_ready[["age", "bmi"]].mean().round(3).tolist(), "<- train ka mean ~0")
print(test_ready[["age", "bmi"]].mean().round(3).tolist(), "<- test ka mean thora alag")
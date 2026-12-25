# try_loader.py
import logging
from core.loader import DataLoader, DataLoadError

logging.basicConfig(level=logging.INFO)

loader = DataLoader()
df = loader.load_csv("data/diabetes_prediction_dataset.csv")
print(df.shape)
print(df.head())

try:
    loader.load_csv("data/koi_file.txt")
except DataLoadError as e:
    print("Error pakda gaya:", e)
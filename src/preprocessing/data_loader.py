
import pandas as pd
from config.config import DATA_PATH, TARGET_COLUMN

def load_data():
    data = pd.read_csv(DATA_PATH)

    X = data.drop(columns=[TARGET_COLUMN])
    y = data[TARGET_COLUMN]

    return X, y

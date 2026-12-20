
import pandas as pd

# Load the dataset
df = pd.read_csv("dataset/Healthcare_Service_Assurance.csv")

# Display first 5 records
print("First 5 Records:")
print(df.head())

# Display dataset shape
print("\nDataset Shape:")
print(df.shape)

# Display column names
print("\nColumn Names:")
print(df.columns.tolist())

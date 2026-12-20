
import pandas as pd

df = pd.read_csv("dataset/Healthcare_Service_Assurance.csv")

print("\n--- DATASET INFORMATION ---")
df.info()

print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

print("\n--- DUPLICATE RECORDS ---")
print(df.duplicated().sum())

print("\n--- STATISTICAL SUMMARY ---")
print(df.describe(include="all"))

print("\n--- DATASET SHAPE ---")
print(df.shape)

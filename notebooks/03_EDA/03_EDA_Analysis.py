import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load cleaned dataset
df = pd.read_csv("dataset/Healthcare_Service_Assurance_Cleaned.csv")
# Display dataset information
print("Dataset Shape:", df.shape)

print("\nFirst 5 Rows:")
print(df.head())
print("\nDataset Information:")
df.info()
# Target Distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="formal_escalation")
plt.title("Formal Escalation Distribution")
plt.xlabel("Formal Escalation (0 = No, 1 = Yes)")
plt.ylabel("Number of Complaints")
plt.savefig("outputs/eda_target_distribution.png")
plt.show()

import pandas as pd

# Load dataset
df = pd.read_csv("data/raw/Instagram_Reels_Data_Cleaned.csv")

# Show basic info
print("Shape:", df.shape)
print("\nColumns:", df.columns.tolist())
print("\nMissing values:\n", df.isnull().sum())

# Show first 5 rows
print("\nSample data:\n", df.head())

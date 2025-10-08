import pandas as pd
import numpy as np
import random

# Load processed dataset
df = pd.read_csv("data/processed/reels_dataset.csv")

# Drop unwanted index column if exists
if "Unnamed: 0" in df.columns:
    df = df.drop(columns=["Unnamed: 0"])

# ---- Synthetic Engagement Features ----
np.random.seed(42)

# Views: between 1,000 and 100,000 (correlated with topic a little)
df["views"] = np.random.randint(1000, 100000, size=len(df))

# Likes: around 5-20% of views
df["likes"] = (df["views"] * np.random.uniform(0.05, 0.20, size=len(df))).astype(int)

# Comments: 0.5-2% of views
df["comments"] = (df["views"] * np.random.uniform(0.005, 0.02, size=len(df))).astype(int)

# Shares: 1-5% of views
df["shares"] = (df["views"] * np.random.uniform(0.01, 0.05, size=len(df))).astype(int)

# ---- Synthetic Audio Features ----
audio_ids = [f"A{i}" for i in range(100, 500)]  # pool of audio IDs
moods = ["upbeat", "chill", "sad", "happy", "trendy", "romantic"]

df["audio_id"] = [random.choice(audio_ids) for _ in range(len(df))]
df["audio_popularity"] = np.random.randint(10, 100, size=len(df))  # 10–100 score
df["audio_mood"] = [random.choice(moods) for _ in range(len(df))]
df["tempo"] = np.random.randint(70, 150, size=len(df))  # BPM

# ---- Save Augmented Dataset ----
output_path = "data/processed/reels_dataset_augmented.csv"
df.to_csv(output_path, index=False)

print(f"✅ Augmented dataset saved to {output_path}")
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())

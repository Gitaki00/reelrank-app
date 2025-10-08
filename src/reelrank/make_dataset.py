import pandas as pd
import numpy as np

# Simulate dummy data
np.random.seed(42)
N = 200  # number of reels

data = {
    "id": range(1, N+1),
    "caption_length": np.random.randint(5, 50, N),
    "num_hashtags": np.random.randint(0, 10, N),
    "has_trending_audio": np.random.randint(0, 2, N),
    "video_duration": np.random.randint(5, 60, N),
    "likes": np.random.randint(50, 5000, N),
}

# Let's say views roughly depend on likes, hashtags, and trending audio
data["views"] = (
    data["likes"] * np.random.uniform(1.2, 3.0, N) +
    data["num_hashtags"] * 50 +
    data["has_trending_audio"] * 500 +
    np.random.randint(-300, 300, N)
).astype(int)

df = pd.DataFrame(data)

# Save to data/processed
df.to_csv("data/processed/reels.csv", index=False)
print("✅ Dummy dataset saved to data/processed/reels.csv")
print(df.head())

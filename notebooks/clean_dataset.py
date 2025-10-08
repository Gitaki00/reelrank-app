import pandas as pd

# Load raw dataset
df = pd.read_csv("data/raw/Instagram_Reels_Data_Cleaned.csv")

# 👉 Step 1: Remove duplicates (sometimes same reel is repeated)
df = df.drop_duplicates()

# 👉 Step 2: Handle missing values
# For numeric columns (likes, views, comments) → replace NaN with 0
num_cols = ['Likes', 'Views', 'Comments']
for col in num_cols:
    if col in df.columns:
        df[col] = df[col].fillna(0)

# For text columns (hashtags, caption, audio) → replace NaN with empty string
text_cols = ['Hashtags', 'Caption', 'Audio']
for col in text_cols:
    if col in df.columns:
        df[col] = df[col].fillna("")

# 👉 Step 3: Create extra useful features
if 'Caption' in df.columns:
    df['caption_length'] = df['Caption'].apply(lambda x: len(str(x).split()))

if 'Hashtags' in df.columns:
    df['num_hashtags'] = df['Hashtags'].apply(lambda x: len(str(x).split()))

# 👉 Step 4: Save cleaned dataset
df.to_csv("data/processed/reels_dataset.csv", index=False)

print("✅ Cleaned dataset saved to data/processed/reels_dataset.csv")
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())

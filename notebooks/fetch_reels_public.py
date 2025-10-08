import instaloader
import pandas as pd
import time
import os

# Output folder
os.makedirs("data/raw", exist_ok=True)
csv_path = "data/raw/reels_real.csv"

# Initialize Instaloader
L = instaloader.Instaloader()
L.load_session_from_file("moviemaniac000")  # use your saved session

# Choose account to fetch
username = "moviemaniac000"  # first test with your own account
# You can later replace with another public account (not very famous ones)

try:
    profile = instaloader.Profile.from_username(L.context, username)

    records = []
    count = 0
    for post in profile.get_posts():
        if post.is_video:   # keep only Reels / videos
            records.append({
                "shortcode": post.shortcode,
                "likes": post.likes,
                "comments": post.comments,
                "caption": post.caption,
                "hashtags": [t for t in post.caption_hashtags],
                "video_url": post.video_url,
                "date": post.date_utc
            })
            count += 1
            print(f"Fetched reel {count}: {post.shortcode}")

        if count >= 20:   # limit to 20 reels max to avoid block
            break

        time.sleep(10)  # wait to avoid Instagram ban

    df = pd.DataFrame(records)
    df.to_csv(csv_path, index=False)
    print(f"✅ Saved {len(records)} reels to {csv_path}")

except Exception as e:
    print("⚠️ Could not fetch real reels, falling back to dummy data.")
    dummy_data = [
        {"shortcode": "abc123", "likes": 120, "comments": 5,
         "caption": "Travel vlog in Goa", "hashtags": ["#travel", "#beach"],
         "video_url": "http://dummyvideo.com/1", "date": "2025-08-20"},
        {"shortcode": "xyz789", "likes": 400, "comments": 30,
         "caption": "Cooking pasta tutorial", "hashtags": ["#foodie", "#recipe"],
         "video_url": "http://dummyvideo.com/2", "date": "2025-08-19"},
    ]
    df = pd.DataFrame(dummy_data)
    df.to_csv(csv_path, index=False)
    print(f"✅ Dummy data saved to {csv_path}")

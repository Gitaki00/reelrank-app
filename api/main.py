# api/main.py
from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
import random
from fastapi.middleware.cors import CORSMiddleware
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "src", "reelrank", "models", "reelrank_model.pkl")
ENCODER_PATH = os.path.join(BASE_DIR, "src", "reelrank", "models", "encoders.pkl")
DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "final_with_engagement.csv")

# Load trained model & encoders
model = joblib.load(MODEL_PATH)
encoders = joblib.load(ENCODER_PATH)
df = pd.read_csv(DATA_PATH)

app = FastAPI(title="ReelRank")

# Allow React frontend to call the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------- Input Schemas ----------------
class ReelDataBefore(BaseModel):
    hashtags_used: str
    num_hashtags: int
    audio_name: str
    audio_mood: str
    video_duration: int

class ReelDataAfter(BaseModel):
    hashtags_used: str
    num_hashtags: int
    audio_name: str
    audio_mood: str
    video_duration: int
    likes: int
    comments: int
    shares: int

# ---------------- Utils ----------------
def safe_transform(encoder, value):
    if value in encoder.classes_:
        return encoder.transform([value])[0]
    else:
        return -1  # fallback for unseen labels

def detect_topic(user_hashtags: str):
    """Detect topic based on hashtags"""
    user_hashtags = user_hashtags.lower()
    if "fashion" in user_hashtags or "style" in user_hashtags:
        return "fashion"
    elif "food" in user_hashtags or "recipe" in user_hashtags:
        return "food"
    elif "travel" in user_hashtags or "wander" in user_hashtags:
        return "travel"
    elif "fitness" in user_hashtags or "gym" in user_hashtags:
        return "fitness"
    elif "music" in user_hashtags or "song" in user_hashtags:
        return "music"
    else:
        return "general"

def generate_suggestions(user_mood: str, user_hashtags: str):
    """Smarter AI-ish suggestions"""
    topic = detect_topic(user_hashtags)

    topic_hashtags = {
        "fashion": ["#ootd", "#style", "#trendalert", "#fashionblogger", "#streetstyle"],
        "food": ["#foodie", "#yummy", "#tasty", "#foodporn", "#homemade"],
        "travel": ["#wanderlust", "#travelgram", "#explore", "#adventure", "#vacation"],
        "fitness": ["#fitlife", "#gymmotivation", "#workout", "#healthylifestyle", "#strength"],
        "music": ["#nowplaying", "#musicislife", "#beats", "#cover", "#livemusic"],
        "general": ["#viral", "#explorepage", "#instagood", "#trending", "#reels"]
    }

    hashtags = random.sample(topic_hashtags[topic], min(3, len(topic_hashtags[topic])))

    # Filter audios by mood if possible
    mood_audios = df[df["audio_mood"].str.lower() == user_mood.lower()]["audio_name"].unique()
    if len(mood_audios) == 0:
        mood_audios = df["audio_name"].unique()
    audio = random.choice(mood_audios)

    # Natural language templates
    templates = [
        f"✨ Nice picks! To boost reach in {topic}, try using {', '.join(hashtags)}. The audio '{audio}' vibes well with {user_mood} mood.",
        f"🔥 You're on trend! Add hashtags like {', '.join(hashtags)} to push further. '{audio}' is a great fit for {user_mood} reels.",
        f"💡 Great start! Since you’re into {topic}, hashtags {', '.join(hashtags)} could help. The audio '{audio}' is trending now!",
        f"🚀 Almost viral-ready! Mix in {', '.join(hashtags)}. Try '{audio}' to ride the {user_mood} wave."
    ]

    return random.choice(templates)

# ---------------- Routes ----------------
@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict/before")
def predict_before(data: ReelDataBefore):
    df_input = pd.DataFrame([data.dict()])
    for col in ["hashtags_used", "audio_name", "audio_mood"]:
        df_input[col + "_encoded"] = [safe_transform(encoders[col], df_input[col][0])]

    features = {
        "num_hashtags": df_input["num_hashtags"][0],
        "video_duration": df_input["video_duration"][0],
        "likes": 0,
        "comments": 0,
        "shares": 0,
        "hashtags_used_encoded": df_input["hashtags_used_encoded"][0],
        "audio_name_encoded": df_input["audio_name_encoded"][0],
        "audio_mood_encoded": df_input["audio_mood_encoded"][0],
    }

    X = pd.DataFrame([features])
    prediction = model.predict(X)[0]

    suggestion_text = generate_suggestions(data.audio_mood, data.hashtags_used)

    return {"predicted_views": int(prediction), "suggestion_text": suggestion_text}

@app.post("/predict/after")
def predict_after(data: ReelDataAfter):
    df_input = pd.DataFrame([data.dict()])
    for col in ["hashtags_used", "audio_name", "audio_mood"]:
        df_input[col + "_encoded"] = [safe_transform(encoders[col], df_input[col][0])]

    features = {
        "num_hashtags": df_input["num_hashtags"][0],
        "video_duration": df_input["video_duration"][0],
        "likes": df_input["likes"][0],
        "comments": df_input["comments"][0],
        "shares": df_input["shares"][0],
        "hashtags_used_encoded": df_input["hashtags_used_encoded"][0],
        "audio_name_encoded": df_input["audio_name_encoded"][0],
        "audio_mood_encoded": df_input["audio_mood_encoded"][0],
    }

    X = pd.DataFrame([features])
    prediction = model.predict(X)[0]

    suggestion_text = generate_suggestions(data.audio_mood, data.hashtags_used)

    return {"predicted_views": int(prediction), "suggestion_text": suggestion_text}

# ---------------- Dropdown Options ----------------
@app.get("/audio-options")
def get_audio_options():
    audios = df["audio_name"].dropna().unique().tolist()
    return {"audio_names": audios}

@app.get("/audio-moods")
def get_audio_moods():
    moods = ["happy", "sad", "energetic", "chill", "romantic", "motivational"]
    return {"audio_moods": moods}

# notebooks/train_model.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import os
import matplotlib.pyplot as plt

# -----------------------------
# 1️⃣ Load Dataset
# -----------------------------
df = pd.read_csv("data/processed/final.csv")

# Fill missing values safely
df = df.fillna({
    "num_hashtags": 0,
    "video_duration": 0,
    "likes": 0,
    "comments": 0,
    "shares": 0,
    "hashtags_used": "unknown",
    "audio_name": "unknown",
    "audio_mood": "unknown",
})

# Add engagement score (for AI suggestions later)
df["engagement"] = df["likes"] + df["comments"] + df["shares"]

# -----------------------------
# 2️⃣ Encode categorical columns
# -----------------------------
categorical_cols = ["hashtags_used", "audio_name", "audio_mood"]
encoders = {}

for col in categorical_cols:
    le = LabelEncoder()
    df[col + "_encoded"] = le.fit_transform(df[col].astype(str))
    encoders[col] = le

# -----------------------------
# 3️⃣ Define features and target
# -----------------------------
X = df[[
    "num_hashtags",
    "video_duration",
    "likes",
    "comments",
    "shares",
    "hashtags_used_encoded",
    "audio_name_encoded",
    "audio_mood_encoded"
]]
y = df["views"]

# Make sure X, y have no NaNs
X = X.fillna(0)
y = y.fillna(0)

# -----------------------------
# 4️⃣ Split data
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# 5️⃣ Train RandomForestRegressor
# -----------------------------
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)

# -----------------------------
# 6️⃣ Train LinearRegression
# -----------------------------
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
lr_pred = lr_model.predict(X_test)

# -----------------------------
# 7️⃣ Compare Performance
# -----------------------------
rf_mse = mean_squared_error(y_test, rf_pred)
rf_r2 = r2_score(y_test, rf_pred)

lr_mse = mean_squared_error(y_test, lr_pred)
lr_r2 = r2_score(y_test, lr_pred)

print("\n✅ Model Comparison:")
print("---------------------------------")
print(f"Random Forest → MSE: {rf_mse:.2f} | R²: {rf_r2:.3f}")
print(f"Linear Regression → MSE: {lr_mse:.2f} | R²: {lr_r2:.3f}")
print("---------------------------------")

# -----------------------------
# Visualization (same as before)
# -----------------------------
plt.figure(figsize=(8,6))
plt.scatter(y_test, rf_pred, color='orange', label="Random Forest", alpha=0.6)
plt.scatter(y_test, lr_pred, color='blue', label="Linear Regression", alpha=0.6)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2)
plt.title("Actual vs Predicted Views (RF vs LR)")
plt.xlabel("Actual Views")
plt.ylabel("Predicted Views")
plt.legend()
plt.grid(True)
plt.tight_layout()

os.makedirs("plots", exist_ok=True)
plt.savefig("plots/model_comparison_scatter.png")
plt.show()

# Bar chart comparison
models = ["Random Forest", "Linear Regression"]
mse_values = [rf_mse, lr_mse]
r2_values = [rf_r2, lr_r2]

plt.figure(figsize=(8,4))
plt.subplot(1,2,1)
plt.bar(models, mse_values, color=["orange", "blue"])
plt.title("MSE Comparison")
plt.ylabel("Mean Squared Error")

plt.subplot(1,2,2)
plt.bar(models, r2_values, color=["orange", "blue"])
plt.title("R² Score Comparison")
plt.ylabel("R² Score")

plt.suptitle("Model Performance Comparison", fontsize=14)
plt.tight_layout()
plt.savefig("plots/model_comparison_barchart.png")
plt.show()

# Save models and encoders
MODEL_DIR = "src/reelrank/models"
os.makedirs(MODEL_DIR, exist_ok=True)

joblib.dump(rf_model, os.path.join(MODEL_DIR, "reelrank_model.pkl"))
joblib.dump(encoders, os.path.join(MODEL_DIR, "encoders.pkl"))
df.to_csv("data/processed/final_with_engagement.csv", index=False)

print("\n✅ Models trained and saved successfully!")
print("📊 Scatter plot saved at: plots/model_comparison_scatter.png")
print("📊 Bar chart saved at: plots/model_comparison_barchart.png")

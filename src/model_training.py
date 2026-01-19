
"""Script for model training and registration on HF Hub"""
import pandas as pd
import numpy as np
import joblib
import os
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, r2_score
from datasets import load_dataset
from huggingface_hub import HfApi, login, create_repo

print("🔍 MODEL TRAINING SCRIPT")

# Authentication
hf_token = os.getenv("HF_TOKEN")
login(hf_token)

HF_USERNAME = "Abhik19"

# Load data
print("📥 Loading processed data from HF...")
dataset = load_dataset(f"{HF_USERNAME}/sales-forecast-processed")
train_df = dataset["train"].to_pandas()
test_df = dataset["test"].to_pandas()

target_col = "Product_Store_Sales_Total"
X_train = train_df.drop(columns=[target_col])
y_train = train_df[target_col]
X_test = test_df.drop(columns=[target_col])
y_test = test_df[target_col]

# Train XGBoost
print("⚙️ Training XGBoost...")
model = XGBRegressor(
    n_estimators=100,
    max_depth=7,
    learning_rate=0.1,
    random_state=42,
    verbosity=0
)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
print(f"✅ Test RMSE: {rmse:.4f}, R²: {r2:.4f}")

# Save model
os.makedirs("model_dir", exist_ok=True)
joblib.dump(model, "model_dir/best_model.joblib")
print("✅ Model saved locally")

# Push to HF Model Hub
api = HfApi()
repo_id = f"{HF_USERNAME}/sales-forecast-model"
try:
    create_repo(repo_id, repo_type="model", exist_ok=True)
except:
    pass
api.upload_folder(folder_path="model_dir", repo_id=repo_id, repo_type="model")
print(f"✅ Model pushed to {repo_id}")

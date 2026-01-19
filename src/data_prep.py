
"""Script for data cleaning, feature engineering, and train/test split"""
import pandas as pd
import os
import joblib
from datasets import load_dataset, Dataset, DatasetDict
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from huggingface_hub import login

print("🔍 DATA PREPARATION SCRIPT")

# Authentication
hf_token = os.getenv("HF_TOKEN")
login(hf_token)

HF_USERNAME = "Abhik19"

# Load from HF
print("📥 Loading dataset from Hugging Face...")
dataset = load_dataset(f"{HF_USERNAME}/sales-forecast-dataset")
df = dataset["train"].to_pandas()
print(f"✅ Loaded {len(df)} records")

# Data Cleaning
print("⚙️ Cleaning data...")
df["Product_Weight"] = df["Product_Weight"].fillna(df["Product_Weight"].median())
df["Store_Size"] = df["Store_Size"].fillna(df["Store_Size"].mode()[0])
df["Product_Sugar_Content"] = df["Product_Sugar_Content"].replace({
    "low fat": "Low Fat", "LF": "Low Fat", "Low Sugar": "Low Fat", "reg": "Regular"
})

# Feature Engineering
df["Store_Age"] = 2026 - df["Store_Establishment_Year"]

# Encode categorical
encoders = {}
cat_cols = ["Product_Sugar_Content", "Product_Type", "Store_Size",
            "Store_Location_City_Type", "Store_Type"]
for col in cat_cols:
    le = LabelEncoder()
    df[f"{col}_Encoded"] = le.fit_transform(df[col].astype(str))
    encoders[col] = le

os.makedirs("model_dir", exist_ok=True)
joblib.dump(encoders, "model_dir/encoders.joblib")
print("✅ Encoders saved")

# Split
feature_cols = ["Product_Weight", "Product_Allocated_Area", "Product_MRP", "Store_Age",
                "Product_Sugar_Content_Encoded", "Product_Type_Encoded",
                "Store_Size_Encoded", "Store_Location_City_Type_Encoded", "Store_Type_Encoded"]
target_col = "Product_Store_Sales_Total"

X = df[feature_cols]
y = df[target_col]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

train_df = X_train.copy()
train_df[target_col] = y_train
test_df = X_test.copy()
test_df[target_col] = y_test

# Save locally
os.makedirs("data", exist_ok=True)
train_df.to_csv("data/train_processed.csv", index=False)
test_df.to_csv("data/test_processed.csv", index=False)

# Upload to HF
dataset_dict = DatasetDict({
    "train": Dataset.from_pandas(train_df),
    "test": Dataset.from_pandas(test_df)
})
dataset_dict.push_to_hub(f"{HF_USERNAME}/sales-forecast-processed")
print("✅ Processed data uploaded to HF")

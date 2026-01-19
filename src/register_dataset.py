
"""Script to register raw dataset on Hugging Face Hub"""
import pandas as pd
from datasets import Dataset
import os
from huggingface_hub import login

print("🔍 REGISTER DATASET SCRIPT")

# Authentication
hf_token = os.getenv("HF_TOKEN")
if hf_token:
    login(hf_token)
    print("✅ Logged in to Hugging Face")
else:
    print("❌ HF_TOKEN missing!")
    exit(1)

# Load data
file_path = "data/SuperKart.csv"
if os.path.exists(file_path):
    df = pd.read_csv(file_path)
    print(f"✅ Loaded: {file_path}")
else:
    print(f"❌ File not found: {file_path}")
    exit(1)

# Push to Hub
repo_id = "Abhik19/sales-forecast-dataset"
dataset = Dataset.from_pandas(df)
dataset.push_to_hub(repo_id)
print(f"✅ Dataset registered: {repo_id}")

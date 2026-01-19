
"""Script to deploy Streamlit app to Hugging Face Spaces"""
from huggingface_hub import HfApi, login, create_repo
import os
from datetime import datetime

print("🔍 DEPLOYMENT SCRIPT")

# Authentication
hf_token = os.getenv("HF_TOKEN")
login(hf_token)

HF_USERNAME = "Abhik19"
space_id = f"{HF_USERNAME}/sales-forecast-app"
deploy_folder = "deployment"

timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
commit_msg = f"CI/CD Deployment: {timestamp}"

print(f"🚀 Deploying to {space_id}...")

api = HfApi()
try:
    create_repo(repo_id=space_id, repo_type="space", space_sdk="docker", exist_ok=True)
    api.upload_folder(
        folder_path=deploy_folder,
        repo_id=space_id,
        repo_type="space",
        commit_message=commit_msg
    )
    print("✅ Deployment successful!")
except Exception as e:
    print(f"❌ Deployment failed: {e}")
    exit(1)

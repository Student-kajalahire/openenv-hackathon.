"""
deploy_to_hf.py — Deploy the Data Analyst Sandbox to Hugging Face Spaces.
Uses huggingface_hub API directly (more reliable than openenv push on Windows).
"""
import os
from huggingface_hub import HfApi, create_repo

REPO_ID = "vary27/data-analyst-env"
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

api = HfApi()

# Step 1: Create the Space (Docker type)
print(f"Creating Space: {REPO_ID} ...")
try:
    create_repo(
        repo_id=REPO_ID,
        repo_type="space",
        space_sdk="docker",
        exist_ok=True,
    )
    print(f"  Space created/exists ✅")
except Exception as e:
    print(f"  Error creating repo: {e}")
    raise

# Step 2: Upload all project files
print(f"\nUploading files from {PROJECT_DIR} ...")

# List of files/dirs to upload
upload_items = [
    "models.py",
    "client.py",
    "__init__.py",
    "openenv.yaml",
    "pyproject.toml",
    "uv.lock",
    "inference.py",
    "smoke_test.py",
    "Dockerfile",
    "README.md",
    "server/app.py",
    "server/environment.py",
    "server/requirements.txt",
    "tasks/task_1_messy.csv",
    "tasks/task_1_gold.csv",
    "tasks/task_2_users.csv",
    "tasks/task_2_transactions.csv",
    "tasks/task_2_gold.csv",
    "tasks/task_3_messy.csv",
    "tasks/task_3_title_dept_map.csv",
    "tasks/task_3_gold.csv",
]

for item in upload_items:
    local_path = os.path.join(PROJECT_DIR, item)
    if os.path.exists(local_path):
        print(f"  Uploading: {item}")
        api.upload_file(
            path_or_fileobj=local_path,
            path_in_repo=item,
            repo_id=REPO_ID,
            repo_type="space",
        )
    else:
        print(f"  ⚠️  Missing: {item}")

print(f"\n✅ Deployment complete!")
print(f"   Your Space: https://huggingface.co/spaces/{REPO_ID}")
print(f"   It may take 2-3 minutes to build the Docker image on HF Spaces.")

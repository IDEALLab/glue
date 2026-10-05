#!/usr/bin/env python3
"""Maintainer script: upload UAV/subsystems/airfoil_model/cebgan.tar to Hugging Face. Needs HF_TOKEN."""

import os
import sys

# repo root is one level up from utils/
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

try:
    from UAV.utils.load_env import load_env_if_exists
    load_env_if_exists()
except ImportError:
    pass

def upload_model():
    try:
        from huggingface_hub import HfApi, login
        from huggingface_hub.utils import HfHubHTTPError
    except ImportError:
        print("FAIL  huggingface_hub not installed. Install with: pip install huggingface_hub")
        return 1
    
    hf_token = os.getenv("HF_TOKEN")
    hf_username = os.getenv("HF_USERNAME", "IDEALLab")
    
    if not hf_token:
        print("FAIL  HF_TOKEN not found in environment variables")
        print("  Please add HF_TOKEN to your config.env file")
        return 1
    
    project_root = os.path.dirname(script_dir)
    model_path = os.path.join(project_root, "UAV", "subsystems", "airfoil_model", "cebgan.tar")
    
    if not os.path.exists(model_path):
        print(f"FAIL  Model file not found at: {model_path}")
        print("  Please ensure cebgan.tar exists in the airfoil_model directory")
        return 1
    
    file_size_mb = os.path.getsize(model_path) / 1024 / 1024
    print(f"Found model file: {model_path} ({file_size_mb:.2f} MB)")
    
    repo_id = f"{hf_username}/CEB-GAN-airfoil-GLUE"
    filename = "cebgan.tar"
    
    print(f"\nUploading to Hugging Face Hub...")
    print(f"Repository: {repo_id}")
    print(f"File: {filename}")
    
    try:
        login(token=hf_token)
        print("ok    Authenticated with Hugging Face")
        
        api = HfApi()
        
        try:
            api.repo_info(repo_id=repo_id, repo_type="model")
            print(f"ok    Repository {repo_id} exists")
        except HfHubHTTPError as e:
            if e.response.status_code == 404:
                print(f"warn  Repository {repo_id} not found. Creating...")
                api.create_repo(
                    repo_id=repo_id,
                    repo_type="model",
                    private=False,
                    exist_ok=False,
                )
                print(f"ok    Created repository {repo_id}")
            else:
                raise
        
        print(f"\nUploading {filename}...")
        api.upload_file(
            path_or_fileobj=model_path,
            path_in_repo=filename,
            repo_id=repo_id,
            repo_type="model",
        )
        
        print(f"\nok    Successfully uploaded {filename} to {repo_id}")
        print(f"  View at: https://huggingface.co/{repo_id}")
        return 0
        
    except HfHubHTTPError as e:
        if e.response.status_code == 401:
            print(f"FAIL  Authentication failed. Please check your HF_TOKEN")
        elif e.response.status_code == 403:
            print(f"FAIL  Permission denied. Check that you have write access to {repo_id}")
        else:
            print(f"FAIL  Upload failed: {e}")
        return 1
    except Exception as e:
        print(f"FAIL  Error uploading model: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    sys.exit(upload_model())


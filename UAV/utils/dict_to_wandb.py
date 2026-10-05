from typing import Dict
import os
import wandb
import torch
import tempfile


def save_dict_to_wandb_artifact(data: Dict, name: str, artifact_type: str):
    # Saves a dictionary to a .pt file and logs it as a wandb artifact.
    
    # Use a temporary file to avoid race conditions with concurrent runs
    fd, path = tempfile.mkstemp(suffix=".pt")
    
    try:
        torch.save(data, path)
        
        artifact = wandb.Artifact(name=name, type=artifact_type)
        # Add the file with its original intended name within the artifact
        artifact.add_file(path, name=f"{name}.pt")
        wandb.log_artifact(artifact)
        artifact.wait()  # Wait for upload to complete
    
    finally:
        os.close(fd)
        if os.path.exists(path):
            os.remove(path)

def load_dict_from_wandb_artifact(name: str, artifact_type: str, version: str = "latest") -> Dict:
    # Loads a dictionary from a .pt file in a wandb artifact.
    
    if wandb.run is None:
        raise wandb.Error("Must be in a wandb run to load an artifact.")
    
    try: 
        artifact = wandb.run.use_artifact(f"{name}:{version}", type=artifact_type)
        artifact_dir = artifact.download()
        path = os.path.join(artifact_dir, f"{name}.pt")
        
        data = torch.load(path)
    
    finally:
        pass

    return data


"""Upload trained checkpoints to Hugging Face Hub."""
import os

import modal

image = modal.Image.debian_slim(python_version="3.11").pip_install("huggingface_hub==0.26.2")
vol = modal.Volume.from_name("clm-data", create_if_missing=True, version=2)
app = modal.App("system-one-0.5b-push-checkpoints")


@app.function(image=image, volumes={"/data": vol}, timeout=3600, secrets=[modal.Secret.from_name("hf-secret")])
def push(run: str, repo_id: str):
    from huggingface_hub import HfApi
    vol.reload()
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    out = f"/data/runs/{run}"
    for name in ("best.pt", "latest.pt"):
        path = os.path.join(out, name)
        if os.path.exists(path):
            api.upload_file(path_or_fileobj=path, path_in_repo=f"{run}/{name}", repo_id=repo_id, repo_type="model")
            print("uploaded", path, flush=True)
    vol.commit()
    return {"run": run, "repo_id": repo_id}


@app.local_entrypoint()
def main(run: str = "mid", repo_id: str = "arkobera77/system-one-qwen2.5-0.5b"):
    print(push.remote(run, repo_id))

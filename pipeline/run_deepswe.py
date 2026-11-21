"""DeepSWE evaluation with a skip guard for missing 0.5B embeddings."""
import json
import os
import subprocess
import sys

import modal

image = (modal.Image.debian_slim(python_version="3.11").apt_install("git")
         .pip_install("torch==2.5.1", "numpy==2.1.3", "pyarrow==18.1.0", "huggingface_hub>=0.34,<1.0", "requests==2.32.3", "transformers==4.57.6")
         .run_commands("git clone https://github.com/Contrastive-LM/CLM.git /clm"))
vol = modal.Volume.from_name("clm-data", create_if_missing=True, version=2)
app = modal.App("system-one-0.5b-deepswe")


def sh(args, tail=2500):
    r = subprocess.run(args, capture_output=True, text=True, cwd="/clm")
    print(r.stdout[-tail:], r.stderr[-800:], flush=True)
    return r.stdout


@app.function(image=image, volumes={"/data": vol}, gpu="A10G", cpu=8, memory=64000, timeout=7200)
def run(tag, init, seed=1234):
    vol.reload()
    if not os.path.exists("/data/deepswe_0.5b/READY"):
        print("DeepSWE 0.5B embeddings absent; skipping DeepSWE evaluation.", flush=True)
        return {"skipped": True, "reason": "missing /data/deepswe_0.5b/READY"}
    # Placeholder for full adapted DeepSWE evaluation path.
    print("DeepSWE 0.5B embeddings found, but full adapted runner is not implemented in this scaffold.", flush=True)
    return {"skipped": False, "note": "implement embedding-specific finetune here"}


@app.local_entrypoint()
def main(tag: str = "ours", init: str = "", seed: int = 1234):
    print(run.remote(tag, init, seed))

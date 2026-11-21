"""DeepSWE evaluation for the 0.5B pipeline.

If /data/deepswe_0.5b is absent, the run is skipped. Otherwise it fine-tunes on
that embedding directory and evaluates all held-out tasks.
"""
import json
import os
import subprocess
import sys

import modal

COMMIT = "d5f9ef0fd9bde185df0ceaad4f4ecc6cfe8c34f6"
image = (modal.Image.debian_slim(python_version="3.11").apt_install("git")
         .pip_install("torch==2.5.1", "numpy==2.1.3", "pyarrow==18.1.0", "huggingface_hub>=0.34,<1.0", "requests==2.32.3", "transformers==4.57.6")
         .run_commands(f"git clone https://github.com/Contrastive-LM/CLM.git /clm && git -C /clm checkout {COMMIT}"))
vol = modal.Volume.from_name("clm-data", create_if_missing=True, version=2)
app = modal.App("system-one-0.5b-deepswe")
EMB_DIR = "/data/deepswe_0.5b"


def sh(args, tail=2500):
    r = subprocess.run(args, capture_output=True, text=True, cwd="/clm")
    print(r.stdout[-tail:], r.stderr[-800:], flush=True)
    return r.stdout


@app.function(image=image, volumes={"/data": vol}, gpu="A10G", cpu=8, memory=64000, timeout=7200)
def run(tag, init, seed=1234):
    vol.reload()
    if not os.path.exists(os.path.join(EMB_DIR, "metadata.json")):
        print("DeepSWE 0.5B embeddings absent; skipping DeepSWE evaluation.", flush=True)
        return {"skipped": True, "reason": "missing embeddings"}

    from huggingface_hub import hf_hub_download, snapshot_download
    h = snapshot_download("Contrastive-LM/deepswe-clm-heads-8k", local_dir="/tmp/heads")
    path = init if init and init != "authors" else hf_hub_download("Contrastive-LM/CLM-v0.1-8B", "CLM_v0.1-8B.pt")
    out = f"/data/deepswe/{tag}"
    os.makedirs(out, exist_ok=True)

    heldout = set(json.load(open(h + "/heldout_tasks.json")))
    meta = json.load(open(os.path.join(EMB_DIR, "metadata.json")))["samples"]
    keep = [i for i, m in enumerate(meta) if m["task_id"] not in heldout and float(m.get("reward") or 0) > 0.5]
    print("training pairs", len(keep), "tasks", len({meta[i]["task_id"] for i in keep}), flush=True)

    import torch
    os.makedirs("/tmp/deepswe_train", exist_ok=True)
    idx = torch.tensor(keep)
    se = torch.load(os.path.join(EMB_DIR, "state_embeddings.pt"))[idx]
    ae = torch.load(os.path.join(EMB_DIR, "action_embeddings.pt"))[idx]
    torch.save(se, "/tmp/deepswe_train/state_embeddings.pt")
    torch.save(ae, "/tmp/deepswe_train/action_embeddings.pt")
    json.dump({"num_samples": len(keep), "hidden_size": int(se.shape[1]),
               "samples": [meta[i] for i in keep]}, open("/tmp/deepswe_train/metadata.json", "w"))

    sh([sys.executable, "train/finetune.py", "--task", "clm", "--init-ckpt", path, "--out-dir", out,
        "--emb-dir", "/tmp/deepswe_train", "--holdout-tasks", h + "/heldout_tasks.json",
        "--batch", "512", "--seed", str(seed), "--epochs", "20", "--patience", "5"], 900)
    vol.commit()
    res = sh([sys.executable, "evaluation/bon_eval.py", "--hf-dataset", "tarsur385/deepswe-prm-embeddings-8k" if False else None,
              "--embeddings-dir", EMB_DIR, "--checkpoint", out + "/best_head.pt",
              "--tasks-file", h + "/heldout_tasks.json", "--n", "4", "--window", "12"] if False else
              [sys.executable, "evaluation/bon_eval.py", "--embeddings-dir", EMB_DIR,
               "--checkpoint", out + "/best_head.pt", "--tasks-file", h + "/heldout_tasks.json",
               "--n", "4", "--window", "12"])
    print("RESULT", [l for l in res.splitlines() if "[bon]" in l and ("%" in l or "random" in l)], flush=True)
    vol.commit()
    return {"skipped": False}


@app.local_entrypoint()
def main(tag: str = "ours", init: str = "", seed: int = 1234):
    print(run.remote(tag, init, seed))

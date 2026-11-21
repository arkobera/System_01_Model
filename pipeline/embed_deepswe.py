"""Generate Qwen2.5-0.5B DeepSWE-style embedding directories.

Input rollouts must be JSONL with one trajectory step per line:
  {"trajectory_id": ..., "task_id": ..., "step_idx": ..., "reward": ...,
   "model": ..., "config": ..., "state": <str or chat messages>, "action": <str>}

Use --source smoke to create a tiny synthetic embedding directory for pipeline testing.
"""
import json
import os
import random

import modal

image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("vllm==0.11.0", "transformers>=4.56,<5", "pyarrow==18.1.0", "numpy==2.1.3", "huggingface_hub")
         .env({"HF_HOME": "/data/hf"}))
vol = modal.Volume.from_name("clm-data", create_if_missing=True, version=2)
app = modal.App("system-one-0.5b-embed-deepswe")
MODEL_ID = "Qwen/Qwen2.5-0.5B"
MODEL_DIR = "/data/qwen2.5-0.5b"
MAX_LEN = 8192


def make_smoke_rollouts(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    samples = [
        {"trajectory_id": "t0", "task_id": "task_a", "step_idx": 0, "reward": 1.0, "model": "smoke", "config": "c0",
         "state": "Fix the bug in parser.py", "action": "sed -i 's/foo/bar/' parser.py"},
        {"trajectory_id": "t0", "task_id": "task_a", "step_idx": 1, "reward": 1.0, "model": "smoke", "config": "c0",
         "state": "Run the tests", "action": "pytest -q"},
        {"trajectory_id": "t1", "task_id": "task_b", "step_idx": 0, "reward": 0.0, "model": "smoke", "config": "c0",
         "state": "Fix the bug in parser.py", "action": "rm parser.py"},
    ]
    with open(path, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")


@app.cls(image=image, volumes={"/data": vol}, gpu="A10G", cpu=8, memory=48000, timeout=7200, scaledown_window=120)
class Embedder:
    @modal.enter()
    def load(self):
        from transformers import AutoTokenizer
        from vllm import LLM
        vol.reload()
        self.tok = AutoTokenizer.from_pretrained(MODEL_DIR)
        self.llm = LLM(model=MODEL_DIR, runner="pooling", max_model_len=MAX_LEN, gpu_memory_utilization=0.85, enforce_eager=False)

    def ids_for(self, value, keep_tail=True):
        if isinstance(value, list):
            ids = self.tok.apply_chat_template(value, tokenize=True, add_generation_prompt=False)
            if hasattr(ids, "keys"):
                ids = ids["input_ids"]
            ids = list(ids)
        else:
            ids = self.tok(str(value or " "), add_special_tokens=False)["input_ids"]
        if not ids:
            ids = [self.tok.eos_token_id or 0]
        cap = MAX_LEN - 1
        return ids[-cap:] if keep_tail else ids[:cap]

    @modal.method()
    def run(self, src_path, out_dir):
        import numpy as np
        import torch
        vol.reload()
        if src_path == "smoke":
            src_path = "/tmp/smoke_rollouts.jsonl"
            make_smoke_rollouts(src_path)
        rows = []
        with open(src_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        state_ids = [self.ids_for(r.get("state"), True) for r in rows]
        action_ids = [self.ids_for(r.get("action", " "), False) for r in rows]

        from vllm.inputs import TokensPrompt
        def embed(ids_list):
            out = []
            for i in range(0, len(ids_list), 4096):
                res = self.llm.embed([TokensPrompt(prompt_token_ids=x) for x in ids_list[i:i + 4096]], use_tqdm=False)
                out.append(__import__("numpy").stack([__import__("numpy").asarray(o.outputs.embedding, dtype=__import__("numpy").float32) for o in res]))
            v = __import__("numpy").concatenate(out)
            return (v / (__import__("numpy").linalg.norm(v, axis=1, keepdims=True) + 1e-12)).astype("float16")

        se = embed(state_ids)
        ae = embed(action_ids)
        samples = []
        for r in rows:
            samples.append({
                "trajectory_id": r.get("trajectory_id"),
                "step_idx": r.get("step_idx", 0),
                "task_id": r.get("task_id"),
                "reward": r.get("reward", 0.0),
                "model": r.get("model", "unknown"),
                "config": r.get("config", "default"),
            })
        os.makedirs(out_dir, exist_ok=True)
        import torch as _torch
        _torch.save(_torch.from_numpy(se), os.path.join(out_dir, "state_embeddings.pt"))
        _torch.save(_torch.from_numpy(ae), os.path.join(out_dir, "action_embeddings.pt"))
        with open(os.path.join(out_dir, "metadata.json"), "w", encoding="utf-8") as f:
            json.dump({"num_samples": len(rows), "hidden_size": se.shape[1], "samples": samples}, f)
        vol.commit()
        print(f"embedded {len(rows)} steps -> {out_dir}", flush=True)
        return len(rows)


@app.function(image=image, volumes={"/data": vol}, timeout=14400)
def orchestrate(source, out_dir):
    from huggingface_hub import snapshot_download
    vol.reload()
    snapshot_download(MODEL_ID, local_dir=MODEL_DIR, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"])
    vol.commit()
    n = Embedder().run.remote(source, out_dir)
    print("DONE", n, flush=True)
    return n


@app.local_entrypoint()
def main(source: str = "smoke", out_dir: str = "/data/deepswe_0.5b"):
    print(orchestrate.remote(source, out_dir))

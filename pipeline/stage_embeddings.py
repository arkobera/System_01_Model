"""Sample Q&A pairs and embed them with frozen Qwen2.5-0.5B.

This adapted pipeline does not use the published 8B vectors. It builds its own
50k/50k pretrain/mid-train splits plus held-out evaluation chunks.
"""
import json
import os
import random
import zlib

import modal

image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("vllm==0.11.0", "transformers>=4.56,<5", "datasets==2.21.0", "pyarrow==18.1.0", "numpy==2.1.3", "huggingface_hub")
         .env({"HF_HOME": "/data/hf"}))
vol = modal.Volume.from_name("clm-data", create_if_missing=True, version=2)
app = modal.App("system-one-0.5b-stage-embeddings")
MODEL_ID = "Qwen/Qwen2.5-0.5B"
MODEL_DIR = "/data/qwen2.5-0.5b"
CAP = 1800


@app.function(image=image, volumes={"/data": vol}, cpu=4, memory=32000, timeout=7200)
def build_pairs():
    import pyarrow as pa
    import pyarrow.parquet as pq
    from datasets import load_dataset

    random.seed(1234)
    rows = []
    for split in ("train", "validation"):
        ds = load_dataset("squad_v2", split=split)
        for ex in ds:
            answers = ex.get("answers", {}).get("text", [])
            if not answers:
                continue
            context = ex["context"]
            question = ex["question"]
            answer = answers[0]
            state = f"Question: {question}\nContext: {context}"[:12000]
            doc_id = "doc_" + str(zlib.crc32(context.encode()))
            rows.append({"state": state, "action": answer, "doc_id": doc_id})

    random.shuffle(rows)
    total = len(rows)
    n_hold = min(5000, total // 10)
    n_pre = n_mid = (total - 2 * n_hold) // 2
    if n_pre < 1000 or n_mid < 1000 or n_hold < 1000:
        raise RuntimeError(f"not enough pairs: {total}")

    splits = {
        "pre": rows[:n_pre],
        "mid": rows[n_pre:n_pre + n_mid],
        "hold_gen": rows[n_pre + n_mid:n_pre + n_mid + n_hold],
        "hold_hn": rows[n_pre + n_mid + n_hold:n_pre + n_mid + 2 * n_hold],
    }
    os.makedirs("/data/pairs", exist_ok=True)
    for name, data in splits.items():
        pq.write_table(pa.Table.from_pylist(data), f"/data/pairs/{name}.parquet", compression="zstd")
    vol.commit()
    print({k: len(v) for k, v in splits.items()}, flush=True)
    return {k: len(v) for k, v in splits.items()}


@app.cls(image=image, volumes={"/data": vol}, gpu="A10G", cpu=8, memory=48000, timeout=7200, max_containers=4, scaledown_window=120)
class Embedder:
    @modal.enter()
    def load(self):
        from transformers import AutoTokenizer
        from vllm import LLM
        vol.reload()
        self.tok = AutoTokenizer.from_pretrained(MODEL_DIR)
        self.llm = LLM(model=MODEL_DIR, runner="pooling", max_model_len=2048, gpu_memory_utilization=0.85, enforce_eager=False)

    def embed_texts(self, texts, cap):
        import numpy as np
        from vllm.inputs import TokensPrompt
        ids_list = []
        for t in texts:
            ids = self.tok(t or " ", add_special_tokens=False)["input_ids"][:cap]
            if not ids:
                ids = [self.tok.eos_token_id or 0]
            ids_list.append(ids)
        out = []
        for i in range(0, len(ids_list), 4096):
            res = self.llm.embed([TokensPrompt(prompt_token_ids=x) for x in ids_list[i:i + 4096]], use_tqdm=False)
            out.append(np.stack([np.asarray(o.outputs.embedding, dtype=np.float32) for o in res]))
        v = np.concatenate(out)
        return (v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12)).astype("float16")

    @modal.method()
    def run(self, src_path, out_dir):
        import numpy as np
        import pyarrow.parquet as pq
        vol.reload()
        tab = pq.read_table(src_path)
        states = tab.column("state").to_pylist()
        actions = tab.column("action").to_pylist()
        docs = tab.column("doc_id").to_pylist()
        q = self.embed_texts(states, CAP)
        a = self.embed_texts(actions, 512)
        os.makedirs(out_dir, exist_ok=True)
        np.save(os.path.join(out_dir, "chunk_0000_q.npy"), q)
        np.save(os.path.join(out_dir, "chunk_0000_a.npy"), a)
        import pyarrow as pa
        pq.write_table(pa.Table.from_pylist([{"doc_id": d} for d in docs]), os.path.join(out_dir, "chunk_0000_meta.parquet"))
        vol.commit()
        print(f"{src_path}: {len(states)} pairs -> {out_dir}", flush=True)
        return src_path, len(states)


@app.function(image=image, volumes={"/data": vol}, timeout=14000)
def orchestrate():
    from huggingface_hub import snapshot_download
    vol.reload()
    snapshot_download(MODEL_ID, local_dir=MODEL_DIR, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"])
    vol.commit()
    build_pairs.remote()
    vol.reload()
    mapping = {
        "/data/pairs/pre.parquet": "/data/qa/shard_00",
        "/data/pairs/mid.parquet": "/data/qa/shard_01",
        "/data/pairs/hold_gen.parquet": "/data/qa/shard_02",
        "/data/pairs/hold_hn.parquet": "/data/qa/shard_03",
    }
    total = 0
    for src, out_dir in mapping.items():
        r = Embedder().run.remote(src, out_dir)
        total += r[1]
        print(r, "total", total, flush=True)
    print("DONE", total, flush=True)


@app.local_entrypoint()
def main():
    orchestrate.remote()

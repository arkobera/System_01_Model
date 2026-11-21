"""Mine 5-7 hard negatives per pair using frozen Qwen2.5-0.5B answer embeddings."""
import glob
import os

import modal
import numpy as np

image = modal.Image.debian_slim(python_version="3.11").pip_install("torch==2.5.1", "numpy==2.1.3", "pyarrow==18.1.0")
vol = modal.Volume.from_name("clm-data", create_if_missing=True, version=2)
app = modal.App("system-one-0.5b-mine-negs")
NUM_NEGS = 7
CANDS = 64


@app.function(image=image, volumes={"/data": vol}, gpu="A10G", cpu=8, memory=128000, timeout=14400)
def mine():
    import torch
    import torch.nn.functional as F
    import zlib
    import pyarrow.parquet as pq

    vol.reload()
    qa_paths = sorted(glob.glob("/data/qa/shard_*/chunk_*_q.npy"))
    if not qa_paths:
        raise RuntimeError("no qa chunks found")

    # Load all chunks.
    qs = []
    ans = []
    docs = []
    chunk_sizes = []
    for qp in qa_paths:
        a_path = qp.replace("_q.npy", "_a.npy")
        meta_path = qp.replace("_q.npy", "_meta.parquet")
        q = np.load(qp)
        a = np.load(a_path)
        meta = pq.read_table(meta_path, columns=["doc_id"]).column("doc_id").to_pylist()
        doc_ids = [zlib.crc32(x.encode()) for x in meta]
        qs.append(q)
        ans.append(a)
        docs.extend(doc_ids)
        chunk_sizes.append(len(q))

    Q = np.concatenate(qs).astype("float32")
    A = np.concatenate(ans).astype("float32")
    docs = np.asarray(docs, dtype=np.int64)
    n = len(Q)
    device = "cuda"
    Qt = torch.from_numpy(Q).to(device)
    At = torch.from_numpy(A).to(device)
    docst = torch.from_numpy(docs).to(device)

    # Normalize.
    Qt = F.normalize(Qt, dim=-1)
    At = F.normalize(At, dim=-1)

    neg_idx = np.empty((n, NUM_NEGS), dtype=np.int64)
    counts = np.zeros(n, dtype=np.int64)

    block = 1024
    for start in range(0, n, block):
        end = min(start + block, n)
        # similarity: (block, n)
        sim = Qt[start:end] @ At.t()
        # mask gold and same doc
        rows = torch.arange(start, end, device=device)
        # top candidates
        k = min(CANDS, n)
        topv, topi = torch.topk(sim, k=k, dim=1)
        topi = topi.cpu().numpy()
        for local_i in range(end - start):
            gi = start + local_i
            chosen = []
            for cand in topi[local_i]:
                if cand == gi:
                    continue
                if docs[cand] == docs[gi]:
                    continue
                chosen.append(cand)
                if len(chosen) >= NUM_NEGS:
                    break
            # fill if needed
            if len(chosen) < NUM_NEGS:
                extra = np.random.default_rng(gi).choice(n, size=NUM_NEGS - len(chosen), replace=False)
                for e in extra:
                    if e != gi and e not in chosen:
                        chosen.append(int(e))
                        if len(chosen) >= NUM_NEGS:
                            break
            if len(chosen) < NUM_NEGS:
                chosen += [gi] * (NUM_NEGS - len(chosen))
            neg_idx[gi] = np.asarray(chosen[:NUM_NEGS], dtype=np.int64)
            counts[gi] = min(len([c for c in chosen if c != gi]), NUM_NEGS)
            counts[gi] = max(1, counts[gi])

    # Build neg embedding array.
    neg_emb = A[neg_idx].astype("float32")  # (n, NUM_NEGS, DIM)
    neg_emb = neg_emb.astype("float16")

    # Write per-chunk.
    sizes = chunk_sizes
    off = 0
    for qp, sz in zip(qa_paths, sizes):
        out_dir = qp.replace("/qa/", "/neg/").rsplit("/", 1)[0]
        os.makedirs(out_dir, exist_ok=True)
        base = qp.rsplit("/", 1)[-1].replace("_q.npy", "")
        n_arr = neg_emb[off:off + sz]
        c_arr = counts[off:off + sz]
        np.save(os.path.join(out_dir, base + "_n.npy"), n_arr)
        np.save(os.path.join(out_dir, base + "_ncnt.npy"), c_arr.astype("int64"))
        off += sz
        print("wrote", out_dir, base, sz, flush=True)
    vol.commit()
    print("mined", n, flush=True)
    return n


@app.local_entrypoint()
def main():
    print(mine.remote())

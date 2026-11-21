"""Score heads on held-out gen and hard-negative tests."""
import glob
import json
import zlib

import modal

image = modal.Image.debian_slim(python_version="3.11").pip_install("torch==2.5.1", "numpy==2.1.3", "pyarrow==18.1.0")
vol = modal.Volume.from_name("clm-data", create_if_missing=True, version=2)
app = modal.App("system-one-0.5b-final-eval")
DIM = 896
NUM_NEGS = 7


@app.function(image=image, volumes={"/data": vol}, gpu="A10G", cpu=8, memory=96000, timeout=1800)
def run(heads):
    import numpy as np, pyarrow.parquet as pq, torch, torch.nn as nn, torch.nn.functional as F
    dev = "cuda"
    vol.reload()

    def head():
        class H(nn.Module):
            def __init__(s):
                super().__init__()
                s.inp = nn.Linear(DIM, 768); s.hidden = nn.ModuleList([nn.Linear(768, 768)]); s.norms = nn.ModuleList([nn.LayerNorm(768)])
                s.out = nn.Linear(768, 512); s.act = nn.GELU()

            def forward(s, x):
                x = s.act(s.inp(x)); x = s.act(s.norms[0](s.hidden[0](x))); return s.out(x)
        return H().to(dev).eval()

    T = lambda x: torch.from_numpy(x).to(dev).float()

    def rd(c):
        st = f"/data/qa/{c}"
        ids = pq.read_table(st + "_meta.parquet", columns=["doc_id"]).column("doc_id").to_pylist()
        return np.load(st + "_q.npy"), np.load(st + "_a.npy"), np.fromiter((zlib.crc32(x.encode()) for x in ids), dtype=np.int64, count=len(ids))

    # held-out gen: shard_02
    g = [rd("shard_02/chunk_0000")]
    gq, ga, gd = (np.concatenate([x[k] for x in g]) for k in range(3))

    # held-out hn: shard_03
    h = [rd("shard_03/chunk_0000")]
    hq, ha = (np.concatenate([x[k] for x in h]) for k in range(2))
    hn = np.load("/data/neg/shard_03/chunk_0000_n.npy")
    hc = np.load("/data/neg/shard_03/chunk_0000_ncnt.npy")

    @torch.no_grad()
    def pairs(sh, ah, s, q, a, d):
        L, hit, tot = [], 0, 0
        perm = np.random.default_rng(0).permutation(len(q))
        for i in range(0, len(perm) - 1023, 1024):
            b = np.sort(perm[i:i + 1024])
            zq, za = F.normalize(sh(T(q[b])), dim=-1), F.normalize(ah(T(a[b])), dim=-1)
            c = torch.from_numpy(d[b]).to(dev); same = c[None] == c[:, None]; same.fill_diagonal_(False)
            lg = (s * zq @ za.t()).masked_fill(same, float("-inf")); y = torch.arange(len(b), device=dev)
            L.append(((F.cross_entropy(lg, y) + F.cross_entropy(lg.t(), y)) / 2).item()); hit += (lg.argmax(1) == y).sum().item(); tot += len(b)
        return round(float(np.mean(L)), 4), round(hit / tot, 4)

    @torch.no_grad()
    def tricky(sh, ah):
        hit = tot = 0
        for i in range(0, len(hq), 4096):
            j = min(i + 4096, len(hq)); c = torch.from_numpy(hc[i:j].astype(np.int64)).to(dev)
            zq, za = F.normalize(sh(T(hq[i:j])), dim=-1), F.normalize(ah(T(ha[i:j])), dim=-1)
            zn = F.normalize(ah(T(hn[i:j]).view(-1, DIM)), dim=-1).view(j - i, NUM_NEGS, -1)
            neg = torch.einsum("bh,bkh->bk", zq, zn).masked_fill(torch.arange(NUM_NEGS, device=dev)[None] >= c[:, None], -9.0)
            v = c > 0; hit += ((zq * za).sum(-1)[v] > neg[v].max(1).values).sum().item(); tot += v.sum().item()
        return round(hit / tot, 4), tot

    out = {}
    for path in heads:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        sh, ah = head(), head(); sh.load_state_dict(ck["state_head"]); ah.load_state_dict(ck["action_head"])
        s = torch.as_tensor(ck["logit_scale"]).float().exp().clamp(max=100.0).item()
        t, n = tricky(sh, ah); gl, gt = pairs(sh, ah, s, gq, ga, gd)
        out[path] = dict(tricky_top1=t, n=n, gen_loss=gl, gen_top1=gt, scale=round(s, 1), step=ck.get("step"))
        print("RESULT", path, json.dumps(out[path]), flush=True)
    json.dump(out, open("/data/runs/final_eval.json", "w"), indent=1); vol.commit()


@app.local_entrypoint()
def main(heads: str):
    run.remote(heads.split(","))

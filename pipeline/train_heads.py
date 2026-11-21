"""Train the System-One projection heads on Qwen2.5-0.5B embeddings.

Stages:
  pre: 50k pairs, batch 512, lr 0.001, AdamW, weight decay 0, learned temperature.
  mid: warm start from pre, 50k pairs with 7 hard negatives, lr 0.0003.

Post-training is intentionally skipped.
"""
import glob
import json
import math
import os
import queue
import threading
import time

import modal

TORCH = ["torch==2.5.1", "numpy==2.1.3", "pyarrow==18.1.0", "huggingface_hub==0.26.2", "hf_transfer==0.1.8", "wandb==0.18.7"]
image = modal.Image.debian_slim(python_version="3.11").pip_install(*TORCH).env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
vol = modal.Volume.from_name("clm-data", create_if_missing=True, version=2)
app = modal.App("system-one-0.5b-train-heads")

DIM, WIDTH, PROJ = 896, 768, 512
NUM_NEGS = 7
HOLD_GEN = {("shard_02", 0)}
HOLD_HN = {("shard_03", 0)}


def chunks():
    out = []
    for p in sorted(glob.glob("/data/qa/shard_*/chunk_*_q.npy")):
        out.append((p.split("/")[-2], int(p.split("_")[-2])))
    return out


def stem(c, kind="qa"):
    return f"/data/{kind}/{c[0]}/chunk_{c[1]:04d}"


def read_chunk(c, negs=False):
    import numpy as np, pyarrow.parquet as pq, zlib
    d = {"q": np.load(stem(c) + "_q.npy"), "a": np.load(stem(c) + "_a.npy")}
    ids = pq.read_table(stem(c) + "_meta.parquet", columns=["doc_id"]).column("doc_id").to_pylist()
    d["doc"] = np.fromiter((zlib.crc32(x.encode()) for x in ids), dtype=np.int64, count=len(ids))
    if negs:
        d["n"] = np.load(stem(c, "neg") + "_n.npy")
        d["c"] = np.load(stem(c, "neg") + "_ncnt.npy")
    return d


def make_head():
    import torch.nn as nn

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Linear(DIM, WIDTH)
            self.hidden = nn.ModuleList([nn.Linear(WIDTH, WIDTH)])
            self.norms = nn.ModuleList([nn.LayerNorm(WIDTH)])
            self.out = nn.Linear(WIDTH, PROJ)
            self.act = nn.GELU()

        def forward(self, x):
            x = self.act(self.inp(x))
            x = self.act(self.norms[0](self.hidden[0](x)))
            return self.out(x)

    return Head()


def batches(order, group, batch, negs, seed, stop, repeats=1):
    import numpy as np
    from concurrent.futures import ThreadPoolExecutor
    pools, q = queue.Queue(maxsize=1), queue.Queue(maxsize=8)

    def put(where, item):
        while not stop.is_set():
            try:
                where.put(item, timeout=1)
                return
            except queue.Full:
                pass

    def reader():
        with ThreadPoolExecutor(group) as ex:
            for i in range(0, len(order), group):
                if stop.is_set():
                    return
                parts = list(ex.map(lambda c: read_chunk(c, negs), order[i:i + group]))
                data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
                del parts
                put(pools, data)
        put(pools, None)

    def dealer():
        rng = np.random.default_rng(seed)
        while not stop.is_set():
            try:
                data = pools.get(timeout=1)
            except queue.Empty:
                continue
            if data is None:
                break
            for _ in range(repeats):
                idx = rng.permutation(len(data["q"]))
                for j in range(0, len(idx) - batch + 1, batch):
                    if stop.is_set():
                        return
                    b = np.sort(idx[j:j + batch])
                    put(q, {k: v[b] for k, v in data.items()})
        put(q, None)

    threading.Thread(target=reader, daemon=True).start()
    threading.Thread(target=dealer, daemon=True).start()
    while not stop.is_set():
        try:
            item = q.get(timeout=5)
        except queue.Empty:
            continue
        if item is None:
            return
        yield item


@app.function(
    image=image,
    volumes={"/data": vol},
    gpu="A10G",
    cpu=32,
    memory=256000,
    timeout=86000,
    retries=modal.Retries(max_retries=4, initial_delay=30.0),
    secrets=[modal.Secret.from_name("wandb-secret")],
)
def train(stage="pre", init=None, run=None, batch=512, lr=None, max_epochs=None, smoke=False, seed=1234, max_steps=None):
    import numpy as np
    import torch
    import torch.nn.functional as F
    dev = "cuda"
    vol.reload()
    run = run or stage
    out = f"/data/runs/{run}"
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(seed)

    if stage == "pre":
        lr = lr or 0.001
        max_epochs = max_epochs or 20
        order0 = [c for c in chunks() if c not in HOLD_GEN and c not in HOLD_HN]
        group, every, repeats = 4, 200, 1
        negs = False
    elif stage == "mid":
        lr = lr or 0.0003
        max_epochs = max_epochs or 10
        order0 = [c for c in chunks() if c[0] == "shard_01"]
        group, every, repeats = 2, 100, 1
        negs = True
    else:
        raise ValueError("post stage is skipped in this adapted pipeline")

    sh, ah = make_head().to(dev), make_head().to(dev)
    ls = torch.nn.Parameter(torch.tensor(math.log(1 / 0.07), device=dev))
    P = list(sh.parameters()) + list(ah.parameters()) + [ls]
    opt = torch.optim.AdamW(P, lr=lr, weight_decay=0.0)
    if init:
        ck = torch.load(init, map_location="cpu", weights_only=True)
        sh.load_state_dict(ck["state_head"])
        ah.load_state_dict(ck["action_head"])
        ls.data.copy_(torch.as_tensor(ck["logit_scale"]).float().to(dev))

    # validation data
    gen = [read_chunk(c) for c in sorted(HOLD_GEN)]
    gq, ga, gd = (np.concatenate([g[k] for g in gen]) for k in ("q", "a", "doc"))
    hn = [read_chunk(c, True) for c in sorted(HOLD_HN)]
    hq, ha, hd, hneg, hc = (np.concatenate([h[k] for h in hn]) for k in ("q", "a", "doc", "n", "c"))
    del gen, hn

    def T(x):
        return torch.from_numpy(x).to(dev, non_blocking=True).float()

    @torch.no_grad()
    def eval_gen(xq=None, xa=None, xd=None, prefix="gen"):
        xq, xa, xd = (gq, ga, gd) if xq is None else (xq, xa, xd)
        sh.eval(); ah.eval()
        s = ls.exp().clamp(max=100.0)
        L, hit, tot = [], 0, 0
        perm = np.random.default_rng(0).permutation(len(xq))
        for i in range(0, len(perm) - 1023, 1024):
            b = np.sort(perm[i:i + 1024])
            zq, za = F.normalize(sh(T(xq[b])), dim=-1), F.normalize(ah(T(xa[b])), dim=-1)
            d = torch.from_numpy(xd[b]).to(dev)
            same = d[None] == d[:, None]; same.fill_diagonal_(False)
            lg = (s * zq @ za.t()).masked_fill(same, float("-inf"))
            y = torch.arange(len(b), device=dev)
            L.append(((F.cross_entropy(lg, y) + F.cross_entropy(lg.t(), y)) / 2).item())
            hit += (lg.argmax(1) == y).sum().item(); tot += len(b)
        sh.train(); ah.train()
        return {f"{prefix}_loss": float(np.mean(L)), f"{prefix}_top1": hit / tot}

    @torch.no_grad()
    def eval_hn():
        sh.eval(); ah.eval()
        s = ls.exp().clamp(max=100.0)
        hit = tot = 0; L = []
        for i in range(0, len(hq), 4096):
            j = min(i + 4096, len(hq))
            c = torch.from_numpy(hc[i:j].astype(np.int64)).to(dev)
            zq, za = F.normalize(sh(T(hq[i:j])), dim=-1), F.normalize(ah(T(ha[i:j])), dim=-1)
            zn = F.normalize(ah(T(hneg[i:j]).view(-1, DIM)), dim=-1).view(j - i, NUM_NEGS, -1)
            pos = (zq * za).sum(-1, keepdim=True)
            neg = torch.einsum("bh,bkh->bk", zq, zn).masked_fill(torch.arange(NUM_NEGS, device=dev)[None] >= c[:, None], -9.0)
            v = c > 0
            hit += (pos[v, 0] > neg[v].max(1).values).sum().item(); tot += v.sum().item()
            lg = s * torch.cat([pos, neg], 1)
            lg = lg.masked_fill(torch.cat([torch.zeros_like(pos, dtype=torch.bool), neg <= -9.0], 1), float("-inf"))
            L.append(F.cross_entropy(lg[v], torch.zeros(v.sum(), dtype=torch.long, device=dev)).item())
        sh.train(); ah.train()
        return {"hn_top1": hit / tot, "hn_loss": float(np.mean(L)), "hn_n": tot}

    # WandB
    wandb = None
    if os.environ.get("WANDB_API_KEY"):
        try:
            import wandb as _wandb
            _wandb.init(project="system-one-0.5b", name=run, config={"stage": stage, "lr": lr, "batch": batch, "dim": DIM, "width": WIDTH})
            wandb = _wandb
        except Exception as e:
            print("wandb init failed:", repr(e), flush=True)

    step, epoch, best, stale = 0, 0, float("inf"), 0
    latest = f"{out}/latest.pt"
    if os.path.exists(latest):
        ck = torch.load(latest, map_location="cpu", weights_only=False)
        sh.load_state_dict(ck["state_head"]); ah.load_state_dict(ck["action_head"])
        ls.data.copy_(ck["logit_scale"].to(dev)); opt.load_state_dict(ck["opt"])
        step, epoch, best, stale = ck["step"], ck["epoch"], ck["best"], ck["stale"]
        print(f"resumed at step {step}, epoch {epoch}", flush=True)

    def blob():
        return {"state_head": sh.state_dict(), "action_head": ah.state_dict(), "logit_scale": ls.detach().cpu(),
                "hidden_size": DIM, "projection_dim": PROJ, "step": step, "epoch": epoch,
                "cfg": {"model": "Qwen/Qwen2.5-0.5B", "hidden_size": DIM, "projection_dim": PROJ, "width": WIDTH, "depth": 3,
                        "activation": "gelu", "layernorm": True, "residual": False, "batch": batch, "lr": lr, "stage": stage}}

    log = open(f"{out}/log.jsonl", "a")

    def checkpoint(full):
        nonlocal best, stale
        m = eval_gen()
        m.update(eval_hn())
        score = m["hn_loss"] if stage == "mid" else m["gen_loss"]
        m.update(step=step, epoch=epoch, scale=ls.exp().item(), minutes=(time.time() - t0) / 60)
        if score < best - 1e-4:
            best, stale = score, 0
            torch.save(blob(), f"{out}/best.pt")
            m["best"] = True
        else:
            stale += 1
        print(json.dumps(m), flush=True)
        log.write(json.dumps(m) + "\n"); log.flush()
        if wandb:
            wandb.log(m, step=step)
        torch.save({**blob(), "opt": opt.state_dict(), "best": best, "stale": stale}, latest)
        vol.commit()

    t0 = time.time()
    if step == 0:
        checkpoint(True)
    limit = 6 if stage == "pre" else 5
    while epoch < max_epochs and stale < limit and not (max_steps and step >= max_steps):
        rng = np.random.default_rng(seed + epoch)
        order = [order0[i] for i in rng.permutation(len(order0))]
        stop = threading.Event()
        for b in batches(order, group, batch, negs, seed + epoch, stop, repeats):
            q_, a_, d_ = T(b["q"]), T(b["a"]), torch.from_numpy(b["doc"]).to(dev)
            zq, za = F.normalize(sh(q_), dim=-1), F.normalize(ah(a_), dim=-1)
            s = ls.exp().clamp(max=100.0)
            lg = s * zq @ za.t()
            same = d_[None] == d_[:, None]; same.fill_diagonal_(False)
            lg = lg.masked_fill(same, float("-inf"))
            y = torch.arange(len(q_), device=dev)
            back = F.cross_entropy(lg.t(), y)
            if "n" in b:
                c = torch.from_numpy(b["c"].astype(np.int64)).to(dev)
                k = len(c)
                zn = F.normalize(ah(T(b["n"]).view(-1, DIM)), dim=-1).view(k, NUM_NEGS, -1)
                ln = (s * torch.einsum("bh,bkh->bk", zq[:k], zn)).masked_fill(
                    torch.arange(NUM_NEGS, device=dev)[None] >= c[:, None], float("-inf"))
                if k < len(q_):
                    ln = torch.cat([ln, torch.full((len(q_) - k, NUM_NEGS), float("-inf"), device=dev)])
                forw = F.cross_entropy(torch.cat([lg, ln], 1), y)
            else:
                forw = F.cross_entropy(lg, y)
            loss = (forw + back) / 2
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(P, 1.0)
            opt.step()
            step += 1
            if step == 1 or step % 100 == 0:
                print(f"step {step} loss {loss.item():.4f} scale {ls.exp().item():.1f} {(time.time()-t0)/60:.1f} min", flush=True)
                if wandb:
                    wandb.log({"train_loss": loss.item(), "scale": ls.exp().item()}, step=step)
            if step % every == 0:
                checkpoint(step % (every * 4) == 0)
            if (smoke and step >= 30) or (max_steps and step >= max_steps) or stale >= limit:
                stop.set(); break
        stop.set()
        if smoke:
            break
        epoch += 1
        checkpoint(True)
    checkpoint(True)
    m = {"finished": True, "step": step, "best": best, "minutes": (time.time() - t0) / 60}
    print(json.dumps(m), flush=True)
    log.write(json.dumps(m) + "\n"); log.close()
    if wandb:
        wandb.finish()
    vol.commit()
    return m


@app.local_entrypoint()
def main(stage: str = "pre", init: str = "", run: str = "", smoke: bool = False, max_epochs: int = 0, max_steps: int = 0, lr: float = 0.0):
    print(train.remote(stage=stage, init=init or None, run=run or None, smoke=smoke, max_epochs=max_epochs or None, max_steps=max_steps or None, lr=lr or None))

# System-One 0.5B Pipeline

Adapted pipeline using Qwen2.5-0.5B. Post-training is skipped. DeepSWE is skipped if 0.5B embeddings are absent.

## Run order

```bash
modal run --detach stage_embeddings.py
modal run --detach mine_hard_negatives.py
modal run --detach train_heads.py --stage pre --max-steps 0
modal run --detach train_heads.py --stage mid --init /data/runs/pre/best.pt --run mid
modal run final_eval.py --heads "/data/runs/pre/best.pt,/data/runs/mid/best.pt"
modal run run_deepswe.py --tag ours --init /data/runs/mid/best.pt
modal run push_checkpoints.py --run mid --repo-id arkobera77/system-one-qwen2.5-0.5b
```

## Training data

Only **50k samples** were used for pretraining and **50k samples** for mid-training.

## Latest evaluation results

| Checkpoint | Tricky top-1 | Gen loss | Gen top-1 | Scale | Step |
|---|---:|---:|---:|---:|---:|
| `/data/runs/pre/best.pt` | 0.5296 | 3.9235 | 0.2427 | 24.1 | 1800 |
| `/data/runs/mid/best.pt` | 0.8470 | 4.0837 | 0.2375 | 25.9 | 300 |

Post-training was skipped. DeepSWE is skipped when 0.5B embeddings are unavailable.

## Secrets

- `hf-secret`: Hugging Face token
- `wandb-secret`: Weights & Biases API key

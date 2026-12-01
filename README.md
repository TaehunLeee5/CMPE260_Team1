# Policy Optimization for an LLM Wiki Game Agent

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/getting-started/installation/).
Run all commands from the project root.

```bash
uv sync
```

## 1. Preprocess the dataset

Download and extract the graph and plaintext archives from
[Wikispeedia](https://snap.stanford.edu/data/wikispeedia.html).

- Put `articles.tsv`, `links.tsv`, and `shortest-path-distance-matrix.txt` in `data/raw/graph/`.
- Put the article `.txt` files in `data/raw/plaintext/`.

```bash
uv run data/preprocess.py --graph-folder "data/raw/graph" --text-folder "data/raw/plaintext"
```

## 2. Training splits

The splits used for training are included in the repo at `data/processed/final_v2_5000/`
(4,000 train / 500 validation / 500 test pairs). Use these instead of regenerating them:
`data/splits.py` would produce different pairs on another machine.

## 3. Train

All three methods use the same trainer (`training/trainer.py`) and the same settings.
Each run is 50 batches (1,600 episodes).

GRPO:

```bash
uv run python -m training.grpo --batches 50 --no-revisits --output runs/grpo
```

GSPO:

```bash
uv run python -m training.gspo --batches 50 --no-revisits --clip-range 0.1 --output runs/gspo
```

PPO:

```bash
uv run python -m training.ppo --batches 50 --no-revisits --output runs/ppo
```

The defaults are the final setup. Results and checkpoints are saved in the `--output` folder;
`report.json` lists validation results and the best checkpoint. To continue a stopped run,
use the same method with `--resume`:

```bash
uv run python -m training.grpo --resume runs/grpo --batches 50
```

## 4. Evaluate

Base model on validation:

```bash
uv run python -m evaluation.evaluate --tasks data/processed/final_v2_5000/val.json --no-revisits --output evaluation/results/base_val.json
```

Trained model on validation:

```bash
uv run python -m evaluation.evaluate --tasks data/processed/final_v2_5000/val.json --no-revisits --adapter runs/grpo/checkpoints/batch_000040/adapter --output evaluation/results/grpo_val.json
```

Base model on test:

```bash
uv run python -m evaluation.evaluate --tasks data/processed/final_v2_5000/test.json --no-revisits --output evaluation/results/base_test.json
```

Trained model on test:

```bash
uv run python -m evaluation.evaluate --tasks data/processed/final_v2_5000/test.json --no-revisits --adapter runs/grpo/checkpoints/batch_000040/adapter --output evaluation/results/grpo_test.json
```

For GSPO or PPO, replace `grpo` with `gspo` or `ppo`. Replace `batch_000040` with the best
checkpoint listed in that run's `report.json` (GRPO: 40, GSPO: 50, PPO: 50).

Agent behavior on the test results:

```bash
uv run python -m evaluation.behavior_stats evaluation/results/base_test.json evaluation/results/grpo_test.json evaluation/results/gspo_test.json evaluation/results/ppo_test.json
```

## 5. Settings for a fair comparison

Every method uses these settings:

| Setting | Value |
|---|---|
| Data | `data/processed/final_v2_5000` splits |
| Model | Qwen3-1.7B, LoRA rank 8, alpha 16, dropout 0, all linear layers |
| Environment | 20 actions, self-links removed, no-revisits rule (`--no-revisits`) |
| Prompt | Article text truncated to 4,096 tokens (`--prompt-style article_text`) |
| Reward | `progress` for training; evaluation scores with the success reward |
| Training budget | 1,600 episodes (50 batches × 4 tasks × 8 routes) |
| Updates | 2 epochs per batch, learning rate 3e-5 |
| Validation | 200-pair subset of `val.json` (seed 42), every 10 batches; keep the best checkpoint |
| Evaluation | Greedy decoding; `test.json` only once, for the final model |

Method settings: clip range 0.2 for GRPO and PPO, 0.1 for GSPO (its ratio is per route).
PPO uses GAE with lambda 0.95 and a separate value network (`--gae-lambda`, `--value-learning-rate`,
`--value-steps`; the defaults are the ones used).

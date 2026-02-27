#!/usr/bin/env python
"""Plot average cumulative rewards from structured JSONL logs."""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

_DIR = Path(__file__).resolve().parent
LOGS = _DIR / "logs"

MODES = ["vanilla", "ucb", "eps_greedy", "finetune"]


def load_rewards(path: Path):
    """Read (episode, avg_f1) from JSONL."""
    eps, avgs = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            eps.append(d["ep"])
            avgs.append(d["avg_f1"])
    return eps, avgs


def main():
    plt.figure(figsize=(8, 5))
    for mode in MODES:
        path = LOGS / f"{mode}_rewards.jsonl"
        if not path.exists():
            print(f"Warning: {path} not found, skipping", file=sys.stderr)
            continue
        eps, avgs = load_rewards(path)
        if eps:
            plt.plot(eps, avgs, label=mode)
    plt.xlabel("Episode")
    plt.ylabel("Average cumulative F1")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    out = _DIR / "logs" / "rewards_plot.png"
    plt.savefig(out, dpi=150)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()

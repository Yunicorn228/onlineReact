#!/bin/bash
# Launch 4 OnlineReact experiments in parallel (Linux)
# Output goes to logs/*.log. wandb disabled (placeholder).
# OnlineReact folder is the execution root - run from anywhere: bash /path/to/run_experiments.sh

set -e
cd "$(dirname "$0")"
mkdir -p logs

(python runner.py --mode vanilla --cuda 0 --no_wandb > logs/vanilla.log 2>&1 &)
echo "Started vanilla -> logs/vanilla.log"

(python runner.py --mode ucb --cuda 1 --no_wandb > logs/ucb.log 2>&1 &)
echo "Started ucb -> logs/ucb.log"

(python runner.py --mode eps_greedy --cuda 2 --epsilon 0.1 --no_wandb > logs/eps_greedy.log 2>&1 &)
echo "Started eps_greedy -> logs/eps_greedy.log"

(python runner.py --mode finetune --cuda 3 --no_wandb > logs/finetune.log 2>&1 &)
echo "Started finetune -> logs/finetune.log"

echo "All 4 experiments running. Check logs/ for output."


nohup python runner.py --mode vanilla --cuda 4 --no_wandb > logs/vanilla.log 2>&1 &
nohup python runner.py --mode vanilla_bandit --cuda 4 --no_wandb > logs/vanilla_bandit.log 2>&1 &


nohup python runner.py --mode ucb --cuda 3 --alpha .1 --no_wandb > logs/ucb[.1].log 2>&1 &
nohup python runner.py --mode eps_greedy --cuda 4 --epsilon 0.5 --no_wandb > logs/eps_greedy[0.1].log 2>&1 &
# nohup python runner.py --mode finetune --cuda 3 --no_wandb > logs/finetune.log 2>&1 &

nohup python runner.py --mode ucb --cuda 3 --alpha .3 --no_wandb > logs/ucb[.3].log 2>&1 &
nohup python runner.py --mode eps_greedy --cuda 4 --epsilon 0.7 --no_wandb > logs/eps_greedy[0.3].log 2>&1 &

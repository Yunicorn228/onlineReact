#!/bin/bash
# ToolBench experiments: vanilla baseline + bandit variants
# Run from the OnlineReact directory, or use absolute path.

set -e
cd "$(dirname "$0")"
mkdir -p logs

echo "=== ToolBench experiments ==="

# Vanilla baseline
nohup python runner_toolbench.py \
    --mode vanilla --cuda 0 --no_wandb \
    > logs/tb_vanilla.log 2>&1 &
echo "Started vanilla -> logs/tb_vanilla.log (pid $!)"

# Vanilla bandit (LLM logits with masking, no online learning)
nohup python runner_toolbench.py \
    --mode vanilla_bandit --cuda 0 --no_wandb \
    > logs/tb_vanilla_bandit.log 2>&1 &
echo "Started vanilla_bandit -> logs/tb_vanilla_bandit.log (pid $!)"

# LinUCB with different alpha values
for alpha in 0.1 0.5 1.0; do
    nohup python runner_toolbench.py \
        --mode ucb --alpha $alpha --cuda 0 --no_wandb \
        > logs/tb_ucb_a${alpha}.log 2>&1 &
    echo "Started ucb alpha=$alpha -> logs/tb_ucb_a${alpha}.log (pid $!)"
done

# Epsilon-greedy with different epsilon values
for eps in 0.1 0.3 0.5; do
    nohup python runner_toolbench.py \
        --mode eps_greedy --epsilon $eps --cuda 0 --no_wandb \
        > logs/tb_eg_e${eps}.log 2>&1 &
    echo "Started eps_greedy eps=$eps -> logs/tb_eg_e${eps}.log (pid $!)"
done

echo ""
echo "All experiments launched. Monitor with: tail -f logs/tb_*.log"

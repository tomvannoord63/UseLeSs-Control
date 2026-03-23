#!/bin/bash

# Run experiments on Acrobot-v1 (harder environment than CartPole)

echo "=========================================="
echo "Running Hierarchical PPO Experiments on Acrobot"
echo "=========================================="

# Create output directory
mkdir -p experiments_acrobot

# Experiment 1: Baseline controller
echo -e "\n[1/5] Training Baseline Controller..."
uv run main.py \
    --mode train \
    --env Acrobot-v1 \
    --agent-type baseline \
    --n-iterations 100 \
    --eval-frequency 10 \
    --save-path experiments_acrobot/baseline \
    --run-name acrobot_baseline_seed42 \
    --seed 42 \
    --wandb

# Experiment 2: Hierarchical with K=5
echo -e "\n[2/5] Training Hierarchical (K=5)..."
uv run main.py \
    --mode train \
    --env Acrobot-v1 \
    --agent-type hierarchical \
    --K 5 \
    --n-iterations 100 \
    --eval-frequency 10 \
    --save-path experiments_acrobot/hierarchical_K5 \
    --run-name acrobot_hierarchical_K5_seed42 \
    --seed 42 \
    --wandb

# Experiment 3: Hierarchical with K=10
echo -e "\n[3/5] Training Hierarchical (K=10)..."
uv run main.py \
    --mode train \
    --env Acrobot-v1 \
    --agent-type hierarchical \
    --K 10 \
    --n-iterations 100 \
    --eval-frequency 10 \
    --save-path experiments_acrobot/hierarchical_K10 \
    --run-name acrobot_hierarchical_K10_seed42 \
    --seed 42 \
    --wandb

# Experiment 4: Hierarchical with K=20
echo -e "\n[4/5] Training Hierarchical (K=20)..."
uv run main.py \
    --mode train \
    --env Acrobot-v1 \
    --agent-type hierarchical \
    --K 20 \
    --n-iterations 100 \
    --eval-frequency 10 \
    --save-path experiments_acrobot/hierarchical_K20 \
    --run-name acrobot_hierarchical_K20_seed42 \
    --seed 42 \
    --wandb

# Experiment 5: Hierarchical with K=1 (control for parameter count)
echo -e "\n[5/5] Training Hierarchical (K=1)..."
uv run main.py \
    --mode train \
    --env Acrobot-v1 \
    --agent-type hierarchical \
    --K 1 \
    --n-iterations 100 \
    --eval-frequency 10 \
    --save-path experiments_acrobot/hierarchical_K1 \
    --run-name acrobot_hierarchical_K1_seed42 \
    --seed 42 \
    --wandb

echo -e "\n=========================================="
echo "All Acrobot experiments complete!"
echo "Results saved in experiments_acrobot/"
echo ""
echo "WandB project: hierarchical-ppo"
echo "Success metric: Reward > -200 means solving consistently"
echo "Random policy gets ~-500, good policy gets ~-100 to -150"
echo "Convergence typically by iteration 30-50"
echo "=========================================="

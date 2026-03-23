#!/bin/bash

# Run experiments on LunarLander-v3 (dense rewards, long-horizon planning)
# This is the primary evaluation environment for temporal hierarchy hypothesis

echo "=========================================="
echo "Running Hierarchical PPO Experiments on LunarLander-v3"
echo "=========================================="

# Create output directory
mkdir -p experiments_lunarlander

# Experiment 1: Baseline controller
echo -e "\n[1/5] Training Baseline Controller..."
uv run main.py \
    --mode train \
    --env LunarLander-v3 \
    --agent-type baseline \
    --n-iterations 500 \
    --eval-frequency 10 \
    --save-path experiments_lunarlander/baseline \
    --run-name lunarlander_baseline_seed42 \
    --seed 42 \
    --wandb

# Experiment 2: Hierarchical with K=1 (control for parameter count)
echo -e "\n[2/5] Training Hierarchical (K=1)..."
uv run main.py \
    --mode train \
    --env LunarLander-v3 \
    --agent-type hierarchical \
    --K 1 \
    --n-iterations 500 \
    --eval-frequency 10 \
    --save-path experiments_lunarlander/hierarchical_K1 \
    --run-name lunarlander_hierarchical_K1_seed42 \
    --seed 42 \
    --wandb

# Experiment 3: Hierarchical with K=5
echo -e "\n[3/5] Training Hierarchical (K=5)..."
uv run main.py \
    --mode train \
    --env LunarLander-v3 \
    --agent-type hierarchical \
    --K 5 \
    --n-iterations 500 \
    --eval-frequency 10 \
    --save-path experiments_lunarlander/hierarchical_K5 \
    --run-name lunarlander_hierarchical_K5_seed42 \
    --seed 42 \
    --wandb

# Experiment 4: Hierarchical with K=10
echo -e "\n[4/5] Training Hierarchical (K=10)..."
uv run main.py \
    --mode train \
    --env LunarLander-v3 \
    --agent-type hierarchical \
    --K 10 \
    --n-iterations 500 \
    --eval-frequency 10 \
    --save-path experiments_lunarlander/hierarchical_K10 \
    --run-name lunarlander_hierarchical_K10_seed42 \
    --seed 42 \
    --wandb

# Experiment 5: Hierarchical with K=20
echo -e "\n[5/5] Training Hierarchical (K=20)..."
uv run main.py \
    --mode train \
    --env LunarLander-v3 \
    --agent-type hierarchical \
    --K 20 \
    --n-iterations 500 \
    --eval-frequency 10 \
    --save-path experiments_lunarlander/hierarchical_K20 \
    --run-name lunarlander_hierarchical_K20_seed42 \
    --seed 42 \
    --wandb

echo -e "\n=========================================="
echo "All LunarLander experiments complete!"
echo "Results saved in experiments_lunarlander/"
echo ""
echo "WandB project: hierarchical-ppo"
echo "Success metric: Reward > 200 (solved)"
echo ""
echo "Environment characteristics:"
echo "  - State: 8D (position, velocity, angle, leg contact)"
echo "  - Actions: 4 discrete (nothing, left, main, right engine)"
echo "  - Dense rewards: landing progress, fuel usage, leg contact"
echo "  - Natural hierarchy: strategic approach vs tactical thruster control"
echo ""
echo "Hypothesis to test:"
echo "  Does slow planner (K=10,20) help with strategic landing trajectory"
echo "  while fast controller handles moment-to-moment adjustments?"
echo "=========================================="

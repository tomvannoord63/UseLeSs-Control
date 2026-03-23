#!/bin/bash

# Run experiments on MountainCar-v0 (sparse reward, long-horizon credit assignment)

echo "=========================================="
echo "Running Hierarchical PPO Experiments on MountainCar"
echo "=========================================="

# Create output directory
mkdir -p experiments_mountaincar

# Experiment 1: Baseline controller with higher entropy
echo -e "\n[1/5] Training Baseline Controller (high exploration)..."
uv run main.py \
    --mode train \
    --env MountainCar-v0 \
    --agent-type baseline \
    --n-iterations 500 \
    --eval-frequency 10 \
    --save-path experiments_mountaincar/baseline \
    --run-name mountaincar_baseline_seed42 \
    --seed 42 \
    --c2 0.05 \
    --wandb

# Experiment 2: Hierarchical with K=5
echo -e "\n[2/5] Training Hierarchical (K=5, high exploration)..."
uv run main.py \
    --mode train \
    --env MountainCar-v0 \
    --agent-type hierarchical \
    --K 5 \
    --n-iterations 500 \
    --eval-frequency 10 \
    --save-path experiments_mountaincar/hierarchical_K5 \
    --run-name mountaincar_hierarchical_K5_seed42 \
    --seed 42 \
    --c2 0.05 \
    --wandb

# Experiment 3: Hierarchical with K=10
echo -e "\n[3/5] Training Hierarchical (K=10, high exploration)..."
uv run main.py \
    --mode train \
    --env MountainCar-v0 \
    --agent-type hierarchical \
    --K 10 \
    --n-iterations 500 \
    --eval-frequency 10 \
    --save-path experiments_mountaincar/hierarchical_K10 \
    --run-name mountaincar_hierarchical_K10_seed42 \
    --seed 42 \
    --c2 0.05 \
    --wandb

# Experiment 4: Hierarchical with K=20
echo -e "\n[4/5] Training Hierarchical (K=20, high exploration)..."
uv run main.py \
    --mode train \
    --env MountainCar-v0 \
    --agent-type hierarchical \
    --K 20 \
    --n-iterations 500 \
    --eval-frequency 10 \
    --save-path experiments_mountaincar/hierarchical_K20 \
    --run-name mountaincar_hierarchical_K20_seed42 \
    --seed 42 \
    --c2 0.05 \
    --wandb

# Experiment 5: Hierarchical with K=1 (control for parameter count)
echo -e "\n[5/5] Training Hierarchical (K=1, high exploration)..."
uv run main.py \
    --mode train \
    --env MountainCar-v0 \
    --agent-type hierarchical \
    --K 1 \
    --n-iterations 500 \
    --eval-frequency 10 \
    --save-path experiments_mountaincar/hierarchical_K1 \
    --run-name mountaincar_hierarchical_K1_seed42 \
    --seed 42 \
    --c2 0.05 \
    --wandb

echo -e "\n=========================================="
echo "All MountainCar experiments complete!"
echo "Results saved in experiments_mountaincar/"
echo ""
echo "WandB project: hierarchical-ppo"
echo "Success metric: Reward > -200 (reaching goal before timeout)"
echo "Random policy gets -200 (never reaches goal)"
echo "Good policy gets -110 to -150 (efficient momentum building)"
echo "This environment tests long-horizon credit assignment"
echo "=========================================="

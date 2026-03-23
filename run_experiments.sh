#!/bin/bash

# Run experiments comparing hierarchical vs baseline

echo "=========================================="
echo "Running Hierarchical PPO Experiments"
echo "=========================================="

# Create output directory
mkdir -p experiments

# Experiment 1: Baseline controller
echo -e "\n[1/5] Training Baseline Controller..."
uv run main.py \
    --mode train \
    --agent-type baseline \
    --n-iterations 50 \
    --eval-frequency 10 \
    --save-path experiments/baseline \
    --run-name baseline_seed42 \
    --seed 42

# Experiment 2: Hierarchical with K=5
echo -e "\n[2/5] Training Hierarchical (K=5)..."
uv run main.py \
    --mode train \
    --agent-type hierarchical \
    --K 5 \
    --n-iterations 50 \
    --eval-frequency 10 \
    --save-path experiments/hierarchical_K5 \
    --run-name hierarchical_K5_seed42 \
    --seed 42

# Experiment 3: Hierarchical with K=10
echo -e "\n[3/5] Training Hierarchical (K=10)..."
uv run main.py \
    --mode train \
    --agent-type hierarchical \
    --K 10 \
    --n-iterations 50 \
    --eval-frequency 10 \
    --save-path experiments/hierarchical_K10 \
    --run-name hierarchical_K10_seed42 \
    --seed 42

# Experiment 4: Hierarchical with K=20
echo -e "\n[4/5] Training Hierarchical (K=20)..."
uv run main.py \
    --mode train \
    --agent-type hierarchical \
    --K 20 \
    --n-iterations 50 \
    --eval-frequency 10 \
    --save-path experiments/hierarchical_K20 \
    --run-name hierarchical_K20_seed42 \
    --seed 42

# Experiment 5: Hierarchical with K=1 (high frequency, should match baseline)
echo -e "\n[5/5] Training Hierarchical (K=1)..."
uv run main.py \
    --mode train \
    --agent-type hierarchical \
    --K 1 \
    --n-iterations 50 \
    --eval-frequency 10 \
    --save-path experiments/hierarchical_K1 \
    --run-name hierarchical_K1_seed42 \
    --seed 42

echo -e "\n=========================================="
echo "All experiments complete!"
echo "Results saved in experiments/"
echo "=========================================="
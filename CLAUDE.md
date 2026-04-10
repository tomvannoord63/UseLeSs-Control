# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**UseLeSs** (Unified Latent Space) is a hierarchical reinforcement learning framework exploring multi-frequency control through shared latent representations. It tests whether a slow LSTM planner (~0.1-1 Hz) can provide useful context to a fast MLP controller (~10-100 Hz) through a shared latent space.

### Core Hypothesis
Can temporal hierarchy with shared latent representations improve sample efficiency and performance over single-frequency control?

## Dependencies & Environment

This project uses **uv** for package management (faster than pip):

```bash
# Install dependencies
uv venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
uv pip install -e .

# Or with pip
pip install -e .
```

Dependencies: PyTorch, Gymnasium, NumPy, Matplotlib, Seaborn, WandB (optional)

## Common Commands

### Training
```bash
# Train hierarchical agent (UseLeSs) on CartPole
python main.py --mode train --agent-type hierarchical --K 10

# Train on Acrobot (harder environment)
python main.py --mode train --env Acrobot-v1 --agent-type hierarchical --K 10 --n-iterations 500

# Train baseline (for comparison)
python main.py --mode train --env Acrobot-v1 --agent-type baseline --n-iterations 500

# Quick test (10 iterations)
python main.py --mode train --agent-type hierarchical --n-iterations 10

# With GPU/MPS and WandB logging
python main.py --mode train --agent-type hierarchical --cuda --wandb  # CUDA
python main.py --mode train --agent-type hierarchical --mps --wandb   # Apple Silicon
```

### Evaluation
```bash
# Evaluate trained model
python main.py --mode eval --checkpoint checkpoints/best_model.pt

# Evaluate with rendering
python main.py --mode eval --checkpoint checkpoints/best_model.pt --render
```

### Running Experiments
```bash
# Run full ablation suite on CartPole (baseline + K=1,5,10,20)
bash run_experiments.sh

# Run full ablation suite on Acrobot
bash run_experiments_acrobot.sh

# Run full ablation suite on LunarLander-v2 (primary evaluation)
bash run_experiments_lunarlander.sh
```

### Testing
```bash
# Test model components
python models.py

# Test training pipeline
python train.py
```

## Architecture Overview

### Three-Component Hierarchy

1. **SlowPlanner** ([models.py:10-47](models.py#L10-L47))
   - LSTM that processes state history (seq_len x state_dim)
   - Operates at low frequency (every K timesteps)
   - Outputs plan embeddings in shared latent space
   - Parameters: `state_dim`, `hidden_dim`, `latent_dim`, `num_layers`

2. **FastController** ([models.py:50-86](models.py#L50-L86))
   - MLP that takes current state + plan latent
   - Operates every timestep (high frequency)
   - Outputs action distribution logits
   - Concatenates state and plan embedding as input

3. **HierarchicalPPOAgent** ([models.py:89-312](models.py#L89-L312))
   - Combines planner and controller
   - Manages plan update frequency via `K` parameter
   - Includes value function head and future predictor
   - Handles both components with shared gradients

### Key Design Patterns

**Multi-Frequency Operation**:
- Planner updates every K timesteps: `if self.time_since_plan >= self.K` ([models.py:163](models.py#L163))
- Controller executes every timestep
- Plan embeddings cached and reused between updates

**Shared Latent Space**:
- Both planner and controller receive gradients from same reward signal
- Auxiliary loss encourages predictive representations via future state prediction ([models.py:125-127](models.py#L125-L127), [models.py:278-291](models.py#L278-L291))

**Gradient Flow**:
- During loss computation, plans are recomputed for timesteps where planner was updated ([train.py:250-253](train.py#L250-L253))
- This ensures gradients flow through planner, not just controller
- `plan_update_masks` track when plan was refreshed

## Training Pipeline

### Rollout Collection ([train.py:12-113](train.py#L12-L113))
1. Maintain state history deque (length `history_len`)
2. Track when plan updates occur via `plan_update_masks`
3. Store plan latents for gradient computation
4. Reset agent state on episode boundaries

### GAE Computation ([train.py:116-157](train.py#L116-L157))
- Generalized Advantage Estimation with gamma and lambda
- Advantages normalized for stability
- Returns = advantages + values

### Policy Update ([train.py:160-281](train.py#L160-L281))
- PPO with clipped objective
- Multiple epochs over shuffled mini-batches
- Gradient clipping (max_norm=0.5)
- Loss components:
  - Policy loss (clipped surrogate)
  - Value loss (MSE)
  - Entropy bonus
  - Auxiliary loss (future prediction, hierarchical only)

### Main Training Loop ([train.py:354-518](train.py#L354-L518))
- Collect rollouts → Compute GAE → Update policy
- Periodic evaluation and checkpointing
- Saves best model based on eval reward
- Optional WandB logging

## Important Hyperparameters

### Architecture
- `--K`: Planner update frequency (key ablation parameter)
  - K=1: Same frequency (tests architecture overhead)
  - K=5-20: Actual temporal hierarchy
  - Larger K = slower planner, more frequency separation
- `--latent-dim`: Size of shared latent space (default: 64)
- `--history-len`: State history length for planner (default: 20)

### Training
- `--c3`: Auxiliary loss weight (default: 0.1)
  - Set to 0 to disable future prediction
  - Tests whether predictive representations matter

### PPO Standard
- `--epsilon`: Clip parameter (0.2)
- `--c1`: Value loss weight (0.5)
- `--c2`: Entropy weight (0.01)
- `--gamma`: Discount factor (0.99)
- `--lambda_`: GAE lambda (0.95)

## Ablation Studies

The project is designed for systematic ablations:

1. **Baseline vs Hierarchical**: Does hierarchy help?
2. **Frequency Ratio (K)**: What's optimal temporal separation?
3. **Auxiliary Loss (--c3 0)**: Do predictive representations matter?
4. **K=1 Control**: Is improvement from hierarchy or just more parameters?

See [run_experiments.sh](run_experiments.sh) for automated ablation suite.

## Autonomous Research Loop

The project includes an agentic research harness for overnight hypothesis-driven experiments.
See [AGENT.md](AGENT.md) for the agent's instructions and [hypothesis_log.md](hypothesis_log.md)
for accumulated findings (gitignored — survives `git reset`).

### Setup

```bash
# Start the research environment: Claude in current pane, experiment pane on the right
make research-cmux
```

### Running Experiments

```bash
make experiment                    # LunarLander-v3, K=10, hierarchical (default)
make experiment K=5                # vary K
make experiment TYPE=baseline      # run baseline
make experiment ACCEL=--cuda       # CUDA acceleration
make experiment ACCEL=             # CPU only
make experiment-direct             # foreground run (no cmux required)
```

All runs tee output to `/tmp/useless-experiment.log`. The cmux pane surface ID is saved to
`/tmp/useless-surfaces`.

### Running Experiments (Agent Best Practice)

When running experiments from within a Claude Code session, always use `run_in_background: true`
on the Bash tool call. This lets the process run without blocking the context window and notifies
you automatically when it completes:

```
# CORRECT — non-blocking, gets notified on completion
Bash(run_in_background=true):
  while ps aux | grep -q "[PID]"; do sleep 60; done && grep "AGENT_RESULT" /tmp/...

# WRONG — blocks context window for the entire run duration
Bash: sleep 600 && grep "AGENT_RESULT" /tmp/...
```

For long chains (multiple agents × seeds), use a shell script that runs agents sequentially
within each chain, then launch one chain per seed in parallel — typically 3 processes total:

```bash
# Three chains, each running baseline → lstm-baseline → hierarchical sequentially
bash /tmp/run_chain.sh 42 &   # seed 42
bash /tmp/run_chain.sh 1  &   # seed 1
bash /tmp/run_chain.sh 7  &   # seed 7

# Wait in background — notified when all done
while ps aux | grep -q "[PID1]\|[PID2]\|[PID3]"; do sleep 60; done && echo "done"
```

This avoids MPS/CUDA memory contention (never more than 3 concurrent Python processes) while
minimising wall-clock time.

### Accessing Experiment Logs

Two complementary methods are available:

**Log file** — persists after the process ends. Use for result extraction and targeted search:
```bash
# Extract the final scalar metric
make result
# equivalent:
grep "AGENT_RESULT:" /tmp/useless-experiment.log | tail -1 | awk '{print $2}'

# Check for errors or crashes
grep -i "error\|traceback\|exception" /tmp/useless-experiment.log

# Watch a run in progress
tail -f /tmp/useless-experiment.log
```

**Live pane output** — surface IDs are saved to `/tmp/useless-surfaces` when any `make experiment`
runs. Use `cmux capture-pane` to see recent terminal output including training progress:
```bash
# Read the surface ID
cat /tmp/useless-surfaces           # outputs: EXPERIMENT=surface:XX

# Capture recent pane output (last 30 lines)
make status
# equivalent:
source /tmp/useless-surfaces && cmux capture-pane --surface "$EXPERIMENT" --lines 30

# Check if the run has finished
source /tmp/useless-surfaces && cmux capture-pane --surface "$EXPERIMENT" | grep "Training complete"
```

### Key Files

| File | Tracked | Purpose |
|------|---------|---------|
| `AGENT.md` | yes | Agent instructions: file boundaries, loop procedure, hypotheses |
| `hypothesis_log.md` | **no** | Persistent experiment log; survives `git reset` |
| `/tmp/useless-experiment.log` | no | Output from the most recent experiment run |
| `/tmp/useless-surfaces` | no | cmux pane surface IDs for the current session |

## Code Entry Points

- [main.py](main.py): CLI and experiment orchestration
- [train.py](train.py): Training loop, rollout collection, PPO updates
- [models.py](models.py): All agent architectures
- [utils.py](utils.py): Utility functions (if present)

## Development Notes

### Agent State Management
- Always call `agent.reset()` at episode start ([models.py:136-139](models.py#L136-L139))
- Resets plan latent and time counter
- Critical for correct multi-episode rollouts

### Batching Conventions
- States: `[batch_size, state_dim]`
- State histories: `[batch_size, seq_len, state_dim]`
- Plan latents: `[batch_size, latent_dim]`
- Single-state inputs automatically unsqueezed ([models.py:156-160](models.py#L156-L160))

### Loss Computation Subtlety
Future prediction loss correctly handles temporal relationships:
1. Tracks `episode_ids` and `timesteps` during rollout collection ([train.py:38-39](train.py#L38-L39))
2. Builds lookup table `(episode_id, timestep) -> batch_index` ([models.py:287-290](models.py#L287-L290))
3. Only computes loss when both timestep `t` and `t+K` from same episode are in the batch
4. This ensures planner learns to predict actual future states, not random unrelated states
5. Previous bug: used `idx + K` to index shuffled batch → trained on random pairs ([models.py:282-303](models.py#L282-L303))

### Expected Performance

**CartPole-v1** (easy baseline):
- Baseline: ~200 reward in 200-400 iterations
- Hierarchical K=10: Should match or exceed, potentially faster convergence
- K=1: Should match baseline (proves not just parameter count)

**Acrobot-v1**:
- Random policy: -500 (never reaches goal, times out)
- Target: -200 or better (consistent goal-reaching)
- Good policy: -100 to -150 (efficient swing-up)
- Reward is -1 per timestep until goal reached
- Note: All models (baseline, K=1, K=10) solved this, making it too easy to test hierarchy

**LunarLander-v3** (primary evaluation environment):
- Random policy: ~-300 to -400 (crashes)
- Solved threshold: 200+ average reward over 100 episodes
- State: 8D (x/y position, x/y velocity, angle, angular velocity, leg contacts)
- Actions: 4 discrete (nothing, left engine, main engine, right engine)
- Dense rewards: landing progress (+100-140), leg contact (+10/leg), fuel cost (-0.03 to -0.3)

**Experimental Results** (500 iterations, seed 42):
| Model | Parameters | Best Reward | Final Reward | Status |
|-------|-----------|-------------|--------------|--------|
| Baseline | 18k | **293.08** | 277.77 | ✅ SOLVED (best) |
| K=1 | 243k | 269.87 | 269.87 | ✅ SOLVED |
| K=5 | 243k | 270.20 | 2.06 | ✅ SOLVED (collapsed) |
| K=10 | 243k | 267.04 | 184.20 | ✅ SOLVED (degraded) |
| K=20 | 243k | 230.98 | 173.40 | ✅ SOLVED (degraded) |

**Key Finding**: Baseline (18k params) outperformed all hierarchical variants despite having 12x fewer parameters. Performance degraded as K increased, confirming the "plan staleness" hypothesis: in fast-changing environments, holding plans constant for multiple timesteps provides outdated guidance to the controller.

## Research Context

Inspired by biological motor control where cortex (planning) and spinal cord (reflexes) operate at different frequencies but maintain coordinated representations. Unlike standard hierarchical RL:
- No hand-crafted subgoals or options
- Shared gradients (not separate training)
- Multi-frequency within single forward pass
- End-to-end learning of hierarchy

## File Structure Context

Small, focused codebase (~1000 lines total):
- Single-environment focus (CartPole, extendable)
- Self-contained implementations (no complex dependencies)
- Models, training, and CLI cleanly separated
- Designed for rapid experimentation and ablations

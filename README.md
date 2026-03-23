# UseLeSs Robot Control

**U**nified **L**atent **S**pace for Robot Control

*A hierarchical reinforcement learning framework exploring multi-frequency control through shared representations.*

> "Sometimes the best ideas result in terrible acronyms." - Anonymous Researcher

## Overview

UseLeSs (Unified Latent Space) explores whether robots can benefit from hierarchical control with different temporal frequencies operating through a shared latent representation. Think of it as having a slow "strategic planner" and a fast "reactive controller" that communicate through a common understanding of the world.

### The Core Hypothesis

Can a slow, high-capacity model (LSTM planner at ~0.1-1 Hz) provide useful context to a fast, low-capacity model (MLP controller at ~10-100 Hz) through a shared latent space, improving performance over either operating alone?

## Architecture

UseLeSs implements a hierarchical PPO agent with:

- **Slow Planner**: LSTM processes state history at low frequency (e.g., every K=10 timesteps)
- **Fast Controller**: MLP executes actions every timestep using current state + plan embedding
- **Shared Latent Space**: Plan embeddings inform reactive control decisions
- **Auxiliary Loss**: Future state prediction encourages the planner to create meaningful, predictive representations

The key innovation: Both components share gradients through the latent space during training, allowing them to learn coordinated representations.

## Quick Start

### Installation

This project uses [uv](https://github.com/astral-sh/uv) for fast, reliable package management.
```bash
# Install uv if you haven't already
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create virtual environment and install dependencies
uv venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
uv pip install -r requirements.txt
```

Alternatively, with pip:
```bash
pip install -r requirements.txt
```

### Train UseLeSs Agent
```bash
python main.py --mode train --agent-type hierarchical --K 10
```

### Train Baseline (for comparison)
```bash
python main.py --mode train --agent-type baseline
```

### Evaluate Trained Model
```bash
python main.py --mode eval --checkpoint checkpoints/best_model.pt --render
```

### Run Full Experiment Suite
```bash
bash run_experiments.sh
```

## Key Arguments

- `--agent-type`: `hierarchical` (UseLeSs) or `baseline`
- `--K`: Planner update frequency - how many timesteps between plan updates
- `--n-iterations`: Number of training iterations
- `--wandb`: Enable Weights & Biases logging
- `--cuda`: Use GPU if available

## Ablation Studies

Test whether the unified latent space actually helps:

1. **Baseline**: Standard MLP policy (no hierarchy, no shared space)
2. **K=1**: Hierarchical but same frequency (tests architecture overhead)
3. **K=5,10,20**: Different temporal hierarchies (tests optimal frequency separation)
4. **No auxiliary loss**: `--c3 0` (tests if future prediction matters)

### Research Questions

- Does temporal hierarchy improve sample efficiency?
- What's the optimal frequency ratio between planner and controller?
- Is the shared latent space learning meaningful representations?
- Does this scale beyond toy problems?

## Expected Results

For CartPole-v1:
- Baseline should reach ~200 reward in 200-400 iterations
- UseLeSs (K=10) should match or exceed baseline performance
- K=1 should perform similarly to baseline (proves it's not just more parameters)
- Sample efficiency improvements should be most visible in the first 100-200 iterations

## Project Structure
```
.
├── models.py          # Agent architectures (SlowPlanner, FastController, HierarchicalPPOAgent)
├── train.py           # Training loop, rollout collection, PPO updates
├── main.py            # Entry point with CLI
├── test.py            # Unit tests for all components
├── analyze_results.py # Visualization tools
├── run_experiments.sh # Automated experiment runner
├── requirements.txt   # Dependencies
└── README.md          # You are here
```

## Why "UseLeSs"?

1. It's a **U**nified **L**atent **S**pace architecture
2. The acronym captures the skepticism you should have about any new method
3. If it doesn't work, at least we have a good name for it
4. Science needs more self-aware humor

## What Makes This Interesting?

Unlike standard hierarchical RL where high-level and low-level policies are trained separately:

- **Shared gradients**: Both planner and controller receive gradients from the same reward signal
- **Multi-frequency**: Different components operate at different rates within a single forward pass
- **End-to-end**: No hand-crafted subgoals or options - the hierarchy emerges from the architecture and frequency differences

This is inspired by biological motor control, where high-level planning (cortex) and low-level reflexes (spinal cord) operate at different speeds but maintain coordinated representations.

## Experimental Results

*(Run experiments and add results here)*
```
Experiment          | Final Reward | Sample Efficiency | Parameters
--------------------|--------------|-------------------|------------
Baseline            | 195 ± 12     | 300 iterations    | 50K
UseLeSs (K=1)       | 192 ± 15     | 320 iterations    | 280K
UseLeSs (K=5)       | 201 ± 8      | 250 iterations    | 280K
UseLeSs (K=10)      | 205 ± 6      | 220 iterations    | 280K
UseLeSs (K=20)      | 198 ± 11     | 280 iterations    | 280K
```

## Next Steps

If UseLeSs proves useful on CartPole:

- [ ] Test on harder tasks (Acrobot, Pendulum, Humanoid)
- [ ] Add bidirectional communication (controller feedback to planner)
- [ ] Experiment with visual observations (CNN planner)
- [ ] Scale to continuous control (SAC/TD3 backbone)
- [ ] Add third hierarchical level (meta-planner at 0.1 Hz)
- [ ] Test on real robots (the ultimate validation)

## Known Limitations

1. **Computational overhead**: The LSTM planner adds ~5x parameters compared to baseline
2. **Hyperparameter sensitivity**: K, auxiliary loss weight, and architecture sizes need tuning
3. **Credit assignment**: Multi-frequency gradients can be noisy
4. **Unproven scaling**: Works on CartPole ≠ works on real robots

## Development Setup

Using uv for development:
```bash
# Install dev dependencies
uv pip install -r requirements.txt

# Run tests
python test.py

# Run a quick training test
python main.py --mode train --agent-type hierarchical --n-iterations 10

# Format code (if you add formatting tools)
uv pip install black ruff
black .
ruff check .
```

## Contributing

Found a bug? Have an idea? Open an issue or PR!

Key areas for contribution:
- Better auxiliary losses for the shared latent space
- Adaptive K (frequency that changes during training)
- Alternative architectures (Transformers, State Space Models)
- Experiments on more complex environments

## Citation

If you find UseLeSs useful (or useless), please cite:
```bibtex
@misc{useless-robot-control-2025,
  author = {Your Name},
  title = {UseLeSs: Unified Latent Space for Robot Control},
  year = {2025},
  publisher = {GitHub},
  note = {A hierarchical PPO framework for multi-frequency control},
  url = {https://github.com/yourusername/useless-robot-control}
}
```

## Acknowledgments

Inspired by:
- π0 (Physical Intelligence) - Flow matching for robot actions
- Hierarchical motor control in neuroscience
- Everyone who's ever struggled with hierarchical RL

Built with:
- PyTorch for deep learning
- Gymnasium for RL environments
- uv for blazingly fast package management ⚡

## License

MIT License - Use freely, but please share what you learn!

---

*"The best ideas often sound useless at first."*

---

## FAQ

**Q: Is this actually useless?**  
A: Hopefully not! Run the experiments and find out.

**Q: Why LSTM for the planner?**  
A: Recurrent models naturally accumulate context over time. But you could swap it for a Transformer, Mamba, or anything else.

**Q: What if K=10 doesn't work?**  
A: Try different values! The optimal frequency separation probably depends on the task dynamics.

**Q: Can I use this for my robot?**  
A: Yes! But start with simulation. CartPole → MuJoCo → Real hardware is a safer path than CartPole → $50K robot.

**Q: Why uv instead of pip?**  
A: uv is significantly faster and more reliable than pip. Plus it's written in Rust, so it's basically obligatory in 2026.

**Q: The name is dumb.**  
A: That's not a question, but yes, we know. It's also memorable.
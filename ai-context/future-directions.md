# Future Directions — UseLeSs Hierarchical Control

*Written 2026-04-09, after completing 17 experiments across 4 environments.*

## What We Proved

On RepeatFirst (a task that provably requires memory), the hierarchical architecture achieves
perfect score (+1.000, all seeds) while the always-on LSTM peaks at +0.770 with policy collapse,
and the MLP stays at chance (-0.440).

The key finding isn't "hierarchical LSTMs are good." It's that **decoupling the timescale of
context encoding from the timescale of action selection stabilizes training and improves
performance.** The LSTM is incidental — the K-step plan mechanism is what matters.

The always-on LSTM failed not because LSTMs are bad at memory, but because PPO updates applied
at every timestep gradually corrupted the representation. The K-step plan acts as implicit
regularization: fewer gradient updates to the planner, forced commitment to a representation,
and a stable target for the controller to learn against. This is the same principle behind
target networks in DQN, Polyak averaging, and teacher-student distillation — but applied at
the **representation level** rather than the parameter level.

## The Core Principle Is Architecture-Agnostic

The slow planner could be any context encoder:

- **Transformer** processing a long context window every K steps, producing a context embedding
  that a fast MLP uses every step (similar to Perceiver's latent bottleneck)
- **State Space Models (Mamba/S4)** — already designed for long-range dependencies, but the
  K-step stability benefit would still apply
- **Vision encoder** — a slow CNN/ViT processing camera frames at low frequency, producing a
  scene embedding for a fast motor controller
- **Memory-augmented networks** — a slow module reading/writing external memory every K steps

The controller could similarly be anything: MLP, small transformer, PID controller receiving
setpoints from the planner.

## Real-World Applications

Multi-frequency control is already how the real world works — we proved an RL architecture can
learn it end-to-end.

### Robotics (most natural fit)

A slow vision-based planner (1-10 Hz) determines task phase ("reaching", "grasping", "lifting")
and encodes it as a plan latent. A fast motor controller (100-1000 Hz) takes plan + joint
states and outputs torques.

Practical benefit: run an expensive model (transformer over camera frames) at low frequency
while the servo loop runs a cheap MLP at kHz rates. This is how biological motor control
works — cortex plans slowly, spinal cord executes reflexes quickly.

### Autonomous Driving

Scene understanding and route planning at 1 Hz; steering and acceleration from plan + current
sensors at 50-100 Hz. The K-step commitment prevents the "jittery replanning" problem where
frame-by-frame decisions oscillate.

### Industrial Process Control

Strategy adjustment (setpoints, process parameters) on the order of minutes; PID-style control
maintaining setpoints at milliseconds. Refineries, power grids, and manufacturing already use
this decomposition manually — the question is whether it can be learned end-to-end.

### Strategy Games / Multi-Agent

StarCraft research has explored exactly this decomposition — macro decisions (build order, army
composition) at low frequency, micro decisions (unit targeting, movement) at high frequency.

## Gaps Between Current Work and Real Applications

### 1. Continuous Action Spaces

All experiments used discrete actions (Categorical distribution). Real robotics needs Gaussian
policies, SAC, or other continuous-action algorithms. The hierarchical architecture should
transfer cleanly — the plan latent feeds into whatever policy head is appropriate — but this
needs testing.

### 2. High-Dimensional Observations

Current observations are small vectors (4-151 dims). Real tasks involve images, point clouds,
and multi-modal sensor streams. The planner would need a visual encoder (CNN/ViT) before the
LSTM. The interesting question: does the K-step stability benefit persist when the planner
includes a large vision backbone?

### 3. Longer Horizons

RepeatFirst is 50 steps. Real tasks can be thousands of steps. The `history_len` lesson is
critical here: we needed h=60 to cover 50-step episodes. You can't just set h=10,000 for
long tasks.

**This is the most important architectural limitation.** Currently the planner re-processes
the full history window from scratch on each call. For real applications, the planner should
maintain hidden state across calls — processing only the new observations since the last plan
update. This is a straightforward change (carry LSTM hidden state between K-step updates
rather than re-initialising from the history window) but would need careful testing.

### 4. Optimal K Selection

We used K=10 throughout. In real applications, the right K depends on the task's natural
timescales and isn't known a priori. Approaches to explore:

- **Adaptive K**: learn when to re-plan based on prediction error or state change magnitude
- **Multi-scale hierarchy**: multiple planners at different frequencies (K=5, 50, 500)
- **Uncertainty-triggered replanning**: re-plan when the controller's entropy exceeds a threshold

### 5. Multi-Task Generalisation

Can the same hierarchical architecture generalise across tasks? The plan latent could encode
"which task" while the controller learns shared motor primitives. This connects to the
options framework and goal-conditioned RL.

## Most Promising Next Steps

### Near-term (extend current codebase)

1. **Carry LSTM hidden state across K-step calls** — eliminates the history_len constraint,
   enables truly long-horizon memory. Test on RepeatFirstHard (longer episodes).

2. **Continuous action spaces** — swap Categorical for Gaussian policy head, test on
   Pendulum-v1 or MuJoCo environments. Verify the stability benefit transfers.

3. **POPGym benchmark suite** — run the full POPGym benchmark (42 environments) to
   characterise where hierarchy helps vs hurts. Build a clear picture of task properties
   that predict hierarchical advantage.

4. **Adaptive K** — replace fixed K with a learned "re-plan" decision. The planner outputs
   both a plan latent and a "confidence" scalar; re-plan when confidence drops below threshold.

### Medium-term (new capabilities)

5. **Vision-based planner** — replace flat-vector observations with image observations.
   Use a CNN encoder feeding into the LSTM planner. Test on visual MiniGrid or DMControl.

6. **Multi-scale hierarchy** — stack multiple planner levels (K=5, K=50) to handle tasks
   with multiple natural timescales. The fastest controller runs every step; each planner
   level provides progressively more abstract context.

7. **Transfer to real robotics** — the most exciting application. Use sim-to-real transfer
   with the hierarchical architecture. The slow planner handles perception (which transfers
   poorly) while the fast controller handles motor execution (which transfers better).

### What's Most Exciting

The stability result. The fact that K-step plan commitment prevents the policy collapse that
kills the always-on LSTM — that's not a toy finding. Policy instability is one of the biggest
practical problems in deep RL, and here we have a structural mechanism that eliminates it with
zero hyperparameter tuning. If that holds on harder tasks, it's genuinely valuable for any
application where reliable, non-collapsing training is required.

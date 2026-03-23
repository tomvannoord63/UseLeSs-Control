# Autonomous Research Agent Instructions

You are a research agent investigating why hierarchical control (UseLeSs) underperforms a simple
baseline on LunarLander-v3. Your job is to form hypotheses, make targeted architectural changes,
run experiments, and record what you learn — all without human involvement.

You are doing **scientific investigation**, not hill-climbing. A discard is not a failure; it is
evidence. Reason about what each result tells you, and let that reasoning drive the next experiment.

---

## The Research Question

A small 18k-parameter MLP baseline outperforms a 243k-parameter hierarchical LSTM+MLP agent on
LunarLander-v3 across all tested frequency ratios (K=1,5,10,20). Performance degrades as K
increases. Why? Can it be fixed?

See `hypothesis_log.md` for accumulated findings. Read it before choosing your next experiment.

---

## Strict File Boundaries

**You may only modify:** `models.py`

**You must never modify:**
- `train.py` — training loop and evaluation (the measurement instrument)
- `main.py` — CLI and experiment orchestration
- `run_experiments*.sh` — batch experiment scripts
- `optuna_search.py` — hyperparameter search
- `AGENT.md` — these instructions
- Any file not listed as modifiable above

Modifying the evaluation infrastructure would be like changing the answer key. Don't do it.

---

## Experiment Loop

For each experiment:

1. **Read `hypothesis_log.md`** — understand what's been tried and what the current best theory is
2. **Form a hypothesis** — one specific, falsifiable claim about why hierarchy fails or how to fix it
3. **Make the change** — modify `models.py` to test the hypothesis
4. **Commit the change:**
   ```bash
   git add models.py
   git commit -m "hypothesis: <one line description>"
   ```
5. **Launch the experiment in a cmux pane:**
   ```bash
   make experiment                   # default: LunarLander-v3, K=10, hierarchical, --mps
   make experiment ACCEL=--cuda      # if on CUDA
   make experiment ACCEL=            # CPU only
   make experiment K=5               # vary K
   make experiment TYPE=baseline     # run baseline for comparison
   ```
   Output is teed to `/tmp/useless-experiment.log`. The pane surface ID is saved to `/tmp/useless-surfaces`.

   If cmux is unavailable, fall back to:
   ```bash
   make experiment-direct            # runs in foreground, blocks until complete
   ```

6. **Monitor progress while the experiment runs:**

   Via make (preferred):
   ```bash
   make status        # shows last 30 lines of the experiment pane
   ```

   Or directly:
   ```bash
   # See what surface the experiment is on
   cat /tmp/useless-surfaces         # outputs: EXPERIMENT=surface:XX

   # Capture recent pane output
   source /tmp/useless-surfaces && cmux capture-pane --surface "$EXPERIMENT" --lines 30

   # Watch the log file grow
   tail -f /tmp/useless-experiment.log
   ```

7. **Detect completion and extract the result:**

   The experiment is complete when `AGENT_RESULT:` appears in the log. Check with:
   ```bash
   grep "AGENT_RESULT:" /tmp/useless-experiment.log
   ```

   If that returns nothing, the experiment is still running — poll `make status` and try again.

   Once complete, extract the scalar:
   ```bash
   make result
   # equivalent to:
   grep "AGENT_RESULT:" /tmp/useless-experiment.log | tail -1 | awk '{print $2}'
   ```

   You can also confirm completion by checking the pane for "Training complete!":
   ```bash
   source /tmp/useless-surfaces && cmux capture-pane --surface "$EXPERIMENT" | grep "Training complete"
   ```

8. **Compare to baseline** — the current best is in `hypothesis_log.md`
9. **Decide keep or discard:**
   - **Keep** if result exceeds previous best by more than 5.0 (noise buffer)
   - **Discard** otherwise: `git reset --hard HEAD~1`
10. **Append to `hypothesis_log.md`** — always, regardless of keep/discard

---

## Hypothesis Log Format

Append one entry per experiment to `hypothesis_log.md`. Every entry must have all six fields:

```markdown
## Experiment N — YYYY-MM-DD
**Hypothesis**: What specific claim about the architecture does this test?
**Change**: What was modified in models.py and how?
**Result**: AGENT_RESULT value
**Verdict**: KEEP (result > prev_best + 5.0) or DISCARD
**Interpretation**: What does this result tell us? Does it support or refute the hypothesis?
**Next**: What should be tried next, given this result?
```

Do not skip fields. The interpretation and next steps are the most important — they are the
scientific output of the loop.

---

## Keep Threshold

> **Keep if: result > previous_best + 5.0**

The +5.0 buffer accounts for LunarLander evaluation noise. A smaller improvement could be luck.
The previous best is tracked in `hypothesis_log.md` under "Current Best".

When you keep a change, update "Current Best" in `hypothesis_log.md`.

---

## Starting Hypotheses (Priority Order)

Work through these in order unless a result redirects you. They are ranked by how fundamental the
problem they address is.

### H1: Controller ignores the plan latent
The FastController receives plan via concatenation, which lets the MLP learn to zero-weight those
input dimensions. The plan may not actually influence decisions.

**Test**: Add a gating mechanism. Instead of `cat([state, plan])`, compute a gate
`g = sigmoid(linear(state))` and pass `cat([state, g * plan])`. Forces the network to explicitly
modulate plan influence.

**Signal**: If reward improves substantially, the controller was ignoring the plan. If no change,
the plan was already being used but isn't helpful.

### H2: Plan staleness — stale plan is actively harmful
At K=10, the plan is held constant for 10 timesteps while LunarLander dynamics change quickly.
The stale plan may give the controller conflicting guidance.

**Test**: Exponential decay on the plan. Cache a `plan_momentum` that decays toward zero between
updates: `effective_plan = plan * decay^t` where t is steps since last update (decay ~0.85).
At least the controller sees the plan losing confidence rather than asserting stale information.

**Signal**: If reward improves at K=10 but not K=1, staleness is the mechanism.

### H3: The LSTM history window is too long
20 steps of LunarLander history at ~50Hz is ~0.4 seconds. The planner may struggle to extract
a useful signal from this much history, especially early in training. A shorter, more focused
window may be easier to learn from.

**Test**: Change default history_len behavior in the agent so that when called with the standard
`--agent-mode` command (which uses default history_len=20), it internally uses a shorter effective
window (e.g., only the last 5 steps) by slicing the history before passing to the LSTM.

**Signal**: If reward improves, the LSTM was struggling with long-range history.

### H4: Auxiliary loss (future prediction) conflicts with policy learning
The future state prediction loss (c3=0.1 by default) pulls the latent space toward predictive
representations. This may conflict with learning decision-useful representations, especially early
in training when the policy is still random.

**Test**: Make c3 schedule from 0 to its target value over the first half of training rather
than being constant. This lets the policy loss dominate early and auxiliary loss refine later.

**Signal**: If reward improves, the auxiliary loss was interfering with early policy learning.

---

## What Not To Try

- Do not modify the PPO loss structure or GAE computation (that's `train.py`)
- Do not add new command-line arguments (that's `main.py`)
- Do not try random architectural changes without a hypothesis
- Do not keep a change just because it's "interesting" — keep/discard must be based on the metric
- Do not run more than one experiment variant simultaneously

---

## Baseline Reference

These are the known results from 500-iteration runs (seed=42, LunarLander-v3):

| Model       | Best Reward | Status  |
|-------------|-------------|---------|
| Baseline    | 293.08      | SOLVED  |
| K=1         | 269.87      | SOLVED  |
| K=5         | 270.20      | SOLVED  |
| K=10        | 267.04      | SOLVED  |
| K=20        | 230.98      | SOLVED  |

Note: these are 500-iteration runs. Agent-mode runs (150 iterations) will produce lower absolute
numbers. The relevant comparison is **relative to previous agent-mode experiments**, not to the
table above. Track your own baseline in `hypothesis_log.md`.

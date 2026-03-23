# The Autonomous Research Loop

## Core Idea

Give an AI agent a working experiment harness and let it iterate autonomously overnight. The agent modifies code, runs experiments, evaluates results against a single scalar metric, and decides to keep or discard each change — all without human involvement. You wake up to a log of what was tried and a (hopefully) better model.

The key insight is that many ML research ideas are cheap to evaluate if you accept a fixed, short time budget per experiment. Speed of iteration matters more than depth of any single run.

## The Structure

Three components, strictly separated:

1. **Fixed infrastructure** — data loading, environment setup, evaluation. The agent cannot touch this. This ensures results are comparable across all experiments.

2. **Experiment target** — the single file the agent is allowed to modify. Architecture, hyperparameters, training logic, optimizer settings. Everything the researcher would normally tweak by hand.

3. **Agent instructions** — a plain-language file (not code) describing the research strategy: what to try, what to avoid, how to log results, how to decide keep vs. discard.

## The Experiment Loop

```
while True:
    modify the experiment target
    commit the change to git
    run the experiment for a fixed time budget
    extract the scalar evaluation metric
    if metric improved:
        keep the commit, log as "keep"
    else:
        git reset to previous commit, log as "discard"
```

The agent never pauses to ask a human. It runs until interrupted.

## What Makes This Work

**Fixed time budget.** Each experiment runs for exactly the same wall-clock duration. This makes experiments comparable and keeps the loop fast. The budget should be long enough to get a meaningful signal, short enough to run many experiments per hour.

**Single scalar metric.** Every keep/discard decision reduces to one number. Choosing the right metric is the most important design decision — it should reflect what you actually care about, be fast to compute, and have low enough variance that a single run is informative.

**Git as experiment memory.** Every kept change is a commit. The agent can always reset to a known-good state. The commit history is a record of what worked.

**Strict file separation.** The agent modifying the evaluation code would be like a student changing the answer key. Keeping infrastructure immutable preserves experimental integrity.

## Adapting to a New Domain

To apply this pattern to a new research project, define:

| Element | Question to answer |
|---|---|
| Experiment target | What single file captures the ideas you want to explore? |
| Fixed infrastructure | What must stay constant for results to be comparable? |
| Time budget | How long is long enough to get a signal, short enough to run ~10+/hour? |
| Scalar metric | What single number determines if an experiment succeeded? |
| Agent instructions | What research directions should the agent explore? What's off-limits? |

## Logging

Results should be recorded in a flat file (e.g. TSV) that is **not** tracked by git, so it accumulates across the entire session regardless of resets. Minimum useful columns:

```
commit_hash    metric_value    status(keep/discard/crash)    description
```

The agent writes a brief description of what it changed and why it expected it to help. This is the research log you read in the morning.

## Limitations to Keep in Mind

- **Greedy local search.** The agent hill-climbs with no explicit exploration strategy. It can get stuck in local optima or spend many experiments in an unproductive neighborhood.
- **Noisy metric, single run.** A genuinely good change might get discarded due to run variance. A bad change might get kept. The loop has no statistical rigor.
- **No long-range planning.** The agent decides one experiment at a time. It cannot reason about a sequence of changes that individually look bad but collectively work.
- **Metric gaming.** If the metric can be gamed by a degenerate solution, the agent will find it. The metric and the fixed infrastructure need to be designed carefully together.

## What This Is Good For

Ideas that can be expressed as local modifications to a single file and evaluated quickly against a fixed baseline. Architecture changes, hyperparameter search, loss function variants, optimizer tweaks, regularization strategies.

What it is not good for: ideas that require changing the evaluation setup, ideas whose signal only emerges after long training runs, or ideas that require coordinated changes across many files simultaneously.

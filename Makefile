.PHONY: experiment experiment-direct research-cmux result status wait kill

# ── Defaults ──────────────────────────────────────────────────────────────────
ENV       ?= LunarLander-v3
TYPE      ?= hierarchical
K         ?= 10
ACCEL     ?= --mps
ITERS     ?= 150
SEED      ?= 42
LOG       ?= /tmp/useless-experiment-$(TYPE)-K$(K)-seed$(SEED).log
SURFACES  := /tmp/useless-surfaces

# ── Single experiment (direct, no cmux) ──────────────────────────────────────
# Useful for manual runs or when cmux is not available.
experiment-direct:
	source .venv/bin/activate && python -u main.py --agent-mode --env $(ENV) --agent-type $(TYPE) --K $(K) $(ACCEL) --n-iterations $(ITERS) --seed $(SEED) \
		2>&1 | tee $(LOG)

# ── Launch experiment in a cmux pane ─────────────────────────────────────────
# Creates a new right split, runs the experiment there, tees output to log.
# Saves the pane surface ID to /tmp/useless-surfaces for later capture-pane calls.
#
# Usage:
#   make experiment                        # defaults: LunarLander-v3, K=10, hierarchical
#   make experiment K=5                    # vary K
#   make experiment TYPE=baseline          # run baseline
#   make experiment ENV=CartPole-v1 K=1    # different env
#   make experiment ACCEL=--cuda           # use CUDA instead of MPS
#   make experiment ACCEL=                 # CPU only
experiment:
	@if ! cmux ping >/dev/null 2>&1; then \
		echo "cmux is not running — use 'make experiment-direct' instead."; \
		exit 1; \
	fi
	@if pgrep -f "main.py.*agent-mode" > /dev/null; then \
		echo "Error: an experiment is already running. Run 'make status' to check or 'make kill' to stop it."; \
		exit 1; \
	fi
	@echo "Launching experiment in new pane (ENV=$(ENV), TYPE=$(TYPE), K=$(K), SEED=$(SEED))..."
	@rm -f $(LOG)
	@PANE=$$(cmux new-split right | awk '{print $$2}'); \
	sleep 3; \
	cmux send --surface "$$PANE" \
		"cd $(PWD) && source .venv/bin/activate && python -u main.py --agent-mode --env $(ENV) --agent-type $(TYPE) --K $(K) $(ACCEL) --n-iterations $(ITERS) --seed $(SEED) 2>&1 | tee $(LOG); exit"; \
	cmux send-key --surface "$$PANE" Return; \
	printf "EXPERIMENT=$$PANE\nLOG=$(LOG)\n" > $(SURFACES); \
	echo "Experiment pane: $$PANE"; \
	echo "Surface ID saved to $(SURFACES)"; \
	echo "Log file: $(LOG)"

# ── Check experiment status ───────────────────────────────────────────────────
# Capture recent output from the experiment pane.
status:
	@if [ ! -f $(SURFACES) ]; then \
		echo "No surfaces file found — has an experiment been launched?"; \
		exit 1; \
	fi
	@source $(SURFACES) && cmux capture-pane --surface "$$EXPERIMENT" --lines 30

# ── Kill running experiment ───────────────────────────────────────────────────
kill:
	@if pgrep -f "main.py.*agent-mode" > /dev/null; then \
		pkill -f "main.py.*agent-mode" && echo "Experiment stopped."; \
	else \
		echo "No experiment running."; \
	fi

# ── Wait for experiment completion ───────────────────────────────────────────
# Polls the log every 30s until AGENT_RESULT appears, then prints the result.
# Run this after 'make experiment' to block until the run finishes.
# Use in the background to avoid tying up the terminal:
#   make wait &
wait:
	@if [ ! -f $(SURFACES) ]; then echo "No surfaces file — has an experiment been launched?"; exit 1; fi
	@source $(SURFACES); \
	echo "Waiting for experiment to complete (polling every 30s, log: $$LOG)..."; \
	until grep -q "AGENT_RESULT:" "$$LOG" 2>/dev/null; do sleep 30; done; \
	echo "Experiment complete!"; \
	grep "AGENT_RESULT:" "$$LOG" | tail -1

# ── Extract result from completed experiment ──────────────────────────────────
# Greps the log for the AGENT_RESULT line emitted at end of training.
result:
	@if [ ! -f $(SURFACES) ]; then echo "No surfaces file — has an experiment been launched?"; exit 1; fi
	@source $(SURFACES) && grep "AGENT_RESULT:" "$$LOG" 2>/dev/null | tail -1 | awk '{print $$2}' || echo "No result yet — experiment still running?"

# ── Full research environment (cmux) ─────────────────────────────────────────
# Opens a right split ready for experiments. Claude stays in the current pane.
# The right pane starts idle — use 'make experiment' to launch a run into it.
#
#   Left pane:   Claude Code (current)
#   Right pane:  Experiment runner (idle, ready)
research-cmux:
	@if ! cmux ping >/dev/null 2>&1; then \
		echo "cmux is not running — open cmux first."; \
		exit 1; \
	fi
	@echo "Setting up research environment..."
	@PANE=$$(cmux new-split right | awk '{print $$2}'); \
	cmux send --surface "$$PANE" "cd $(PWD)"; \
	cmux send-key --surface "$$PANE" Return; \
	cmux send --surface "$$PANE" "echo 'Experiment pane ready. Use: make experiment [K=N] [TYPE=baseline]'"; \
	cmux send-key --surface "$$PANE" Return; \
	printf "EXPERIMENT=$$PANE\n" > $(SURFACES); \
	echo "Research environment ready."; \
	echo "Experiment pane: $$PANE"; \
	echo "Run experiments with: make experiment [K=N] [TYPE=baseline] [ENV=...]"

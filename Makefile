# Developer machines use the conda env; CI and other setups pass PY=python.
PY ?= /Users/aakhashkaushik/opt/anaconda3/envs/circuit-council/bin/python
PORT ?= 8080
RUN ?=
REQ ?= RC low-pass filter with 1 kHz cutoff for a 1 Vpp signal
export PYTHONPATH := backend

.PHONY: install lint test smoke check serve run live-check report pdf screenshots

install:
	$(PY) -m pip install -e ".[dev]"

lint:
	$(PY) -m ruff check backend/circuit_council tests_cc

test:
	$(PY) -m pytest

# offline: the canned council on the test backend, with the deliberately flawed first round so the fix loop runs
# pinned offline whatever .env or the shell says: .env ignored, in-process bus
smoke:
	CC_ENV_FILE=none CC_LLM_BACKEND=test CC_MODEL=test:flawed $(PY) -m circuit_council.cli run "$(REQ)" --auto --rounds 1

# stays offline: in-process bus and canned models
check: lint test smoke

serve:
	$(PY) -m circuit_council.cli serve --port $(PORT)

run:
	$(PY) -m circuit_council.cli run "$(REQ)"

# one real run on the configured backend (agent_sdk uses your Claude login)
live-check:
	$(PY) -m circuit_council.cli run "$(REQ)" --auto --rounds 1 --fix-rounds 1

# rebuild a run's report from its event log: HTML + LaTeX only, or with the PDF
report:
	$(PY) -m circuit_council.cli report $(RUN) --no-pdf

pdf:
	$(PY) -m circuit_council.cli report $(RUN)

screenshots:
	$(PY) scripts/ui_screenshots.py

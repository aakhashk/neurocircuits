# Developer machines use the conda env; CI and other setups pass PY=python.
PY ?= /Users/aakhashkaushik/opt/anaconda3/envs/circuit-council/bin/python
PORT ?= 8080
RUN ?=
REQ ?= RC low-pass filter with 1 kHz cutoff for a 1 Vpp signal
export PYTHONPATH := backend

.PHONY: install install-agntcy lint test smoke check agntcy-smoke serve run live-check report pdf screenshots

install:
	$(PY) -m pip install -e ".[dev]"

# optional AGNTCY packages (SLIM, Directory, Observe); slim-bindings and the Directory protobufs come from buf.build
install-agntcy:
	$(PY) -m pip install -e ".[dev,agntcy]" --extra-index-url https://buf.build/gen/python

lint:
	$(PY) -m ruff check backend/circuit_council tests_cc

test:
	$(PY) -m pytest

# offline: the canned council on the test backend, with the deliberately flawed first round so the fix loop runs
# pinned offline whatever .env or the shell says: .env ignored, in-process bus, no Directory, no tracing
smoke:
	CC_ENV_FILE=none CC_FABRIC=local CC_DIRECTORY_ENDPOINT= CC_OBSERVABILITY=off CC_LLM_BACKEND=test CC_MODEL=test:flawed $(PY) -m circuit_council.cli run "$(REQ)" --auto --rounds 1

# stays offline: in-process bus, no SLIM, no Directory, no OTLP
check: lint test smoke

# the AGNTCY stack (docker compose up -d, or hackroute's running stack on the same ports): fabric checks, then the
# canned council over a SLIM group session with Directory records and Observe traces to the collector
agntcy-smoke:
	$(PY) -m circuit_council.cli check
	CC_FABRIC=slim CC_DIRECTORY_ENDPOINT=localhost:8888 CC_OBSERVABILITY=otlp CC_LLM_BACKEND=test CC_MODEL=test:flawed $(PY) -m circuit_council.cli run "$(REQ)" --auto --rounds 1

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

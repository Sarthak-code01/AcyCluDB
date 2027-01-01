# AcyCluDB — One-Command SIGMOD 2027 Reproducibility Makefile
SHELL := /bin/bash

PYTHON ?= $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; else echo python3; fi)
STREAM_DSN ?= host=127.0.0.1 port=55439 dbname=streamdb user=stream password=local_demo_only
SCALE ?= fast
SEEDS ?= 5
PORT ?= 8080

.PHONY: help db-up migrate demo confirm reproduce eval-full figures clean

help:
	@echo "AcyCluDB SIGMOD 2027 Commands:"
	@echo "  make demo                Start PostgreSQL 17, apply migrations, launch live UI on :$(PORT)"
	@echo "  make confirm             Run all Phase 1-4 verification tests & scripts/confirm.py"
	@echo "  make reproduce           Run sigmod_eval.py (SCALE=$(SCALE)) + build all 3 vector-PDF figures"
	@echo "  make eval-full           Run full-scale 5-seed SIGMOD benchmark (50k-200k tuples) + figures"
	@echo "  make figures             Regenerate paper/figures/*.pdf from results/sigmod_eval/summary.json"
	@echo "  make clean               Remove temporary cockpit checkpoint state"

db-up:
	@echo "[AcyCluDB] Starting PostgreSQL 17 via Docker Compose..."
	@docker compose up -d || true
	@sleep 2

migrate:
	@echo "[AcyCluDB] Applying SQL schemas & Phase 3 MVCC migration (if PostgreSQL reachable)..."
	@STREAM_DSN="$(STREAM_DSN)" $(PYTHON) -c "import os; \
try: \
    import psycopg; \
    from streamlab.mvcc_compactor import MVCCCompactor; \
    c = psycopg.connect(os.environ['STREAM_DSN'], connect_timeout=3); \
    MVCCCompactor.apply_migration(c); c.close(); \
    print('  ✓ PostgreSQL 17 MVCC migration verified'); \
except Exception as e: \
    print('  ! PostgreSQL migration skipped (offline or Phase 3 pending):', e)"

demo: db-up migrate
	@echo "[AcyCluDB] Launching SIGMOD 2027 Mission-Control Cockpit at http://localhost:$(PORT)"
	@STREAM_DSN="$(STREAM_DSN)" $(PYTHON) -m uvicorn ui.app:app --host 0.0.0.0 --port $(PORT)

confirm:
	@echo "[AcyCluDB] Running full regression & Phase 4 verification suite..."
	@if [ -f scripts/confirm.py ]; then STREAM_DSN="$(STREAM_DSN)" $(PYTHON) scripts/confirm.py; fi
	@STREAM_DSN="$(STREAM_DSN)" $(PYTHON) -m unittest discover -s tests -v

reproduce:
	@echo "[AcyCluDB] Reproducing SIGMOD 2027 benchmark (scale=$(SCALE), seeds=$(SEEDS))..."
	@STREAM_DSN="$(STREAM_DSN)" $(PYTHON) scripts/sigmod_eval.py --scale $(SCALE) --seeds $(SEEDS)
	@$(PYTHON) scripts/make_figures.py
	@echo "[AcyCluDB] Done! Summary: results/sigmod_eval/summary.json | Figures: paper/figures/*.pdf"

eval-full:
	@$(MAKE) reproduce SCALE=full SEEDS=5

figures:
	@$(PYTHON) scripts/make_figures.py

clean:
	@rm -rf results/cockpit_state

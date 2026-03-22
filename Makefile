.PHONY: setup setup-backend setup-frontend run-backend run-frontend clean

PYTHON := /opt/homebrew/bin/python3.11
BACKEND_DIR := backend
FRONTEND_DIR := frontend

# ── Setup ─────────────────────────────────────────────────────────────────────

setup: setup-backend setup-frontend
	@echo ""
	@echo "Setup complete."
	@echo "  Start backend:  make run-backend"
	@echo "  Start frontend: make run-frontend"

setup-backend:
	@echo "→ Creating Python venv…"
	$(PYTHON) -m venv $(BACKEND_DIR)/.venv
	@echo "→ Installing Python dependencies…"
	$(BACKEND_DIR)/.venv/bin/pip install --upgrade pip -q
	$(BACKEND_DIR)/.venv/bin/pip install -r $(BACKEND_DIR)/requirements.txt -q
	@echo "  Backend ready."

setup-frontend:
	@echo "→ Installing Node dependencies…"
	cd $(FRONTEND_DIR) && npm install
	@echo "  Frontend ready."

# ── Run ───────────────────────────────────────────────────────────────────────

run-backend:
	cd $(BACKEND_DIR) && source .venv/bin/activate && uvicorn main:app --reload --port 8000

run-backend-small:
	cd $(BACKEND_DIR) && source .venv/bin/activate && FALLBACK=1 uvicorn main:app --reload --port 8000

run-frontend:
	cd $(FRONTEND_DIR) && npm run dev

# ── Clean ─────────────────────────────────────────────────────────────────────

clean:
	@echo "→ Removing build artifacts…"
	rm -rf $(BACKEND_DIR)/__pycache__
	rm -rf $(FRONTEND_DIR)/dist
	rm -rf $(FRONTEND_DIR)/.vite
	@echo "  Done."

clean-all: clean
	@echo "→ Removing venv and node_modules…"
	rm -rf $(BACKEND_DIR)/.venv
	rm -rf $(FRONTEND_DIR)/node_modules
	@echo "  Done. Run 'make setup' to reinstall."

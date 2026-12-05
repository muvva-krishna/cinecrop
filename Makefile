.PHONY: setup export-asd benchmark dev test build-frontend samples

UV := uv
BACKEND_DIR := backend
FRONTEND_DIR := frontend
PYTHON := $(BACKEND_DIR)/.venv/bin/python

setup:
	cd $(BACKEND_DIR) && $(UV) venv --python 3.12 .venv
	cd $(BACKEND_DIR) && $(UV) pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
	cd $(BACKEND_DIR) && $(UV) pip install --python .venv/bin/python fastapi "uvicorn[standard]" python-multipart "pydantic>=2.6" python-dotenv numpy scipy opencv-python-headless onnx onnxruntime scenedetect ultralytics python_speech_features pytest httpx
	cd $(BACKEND_DIR) && $(UV) pip install --python .venv/bin/python --no-deps -e .
	$(PYTHON) scripts/fetch_samples.py

samples:
	$(PYTHON) scripts/fetch_samples.py

export-asd:
	cd $(BACKEND_DIR) && .venv/bin/python -m cinecrop.models.export_light_asd

benchmark:
	cd $(BACKEND_DIR) && .venv/bin/python -m cinecrop.eval.runner

test:
	cd $(BACKEND_DIR) && .venv/bin/pytest -v

build-frontend:
	cd $(FRONTEND_DIR) && npm --userconfig=/dev/null install && npm --userconfig=/dev/null run build

dev:
	@echo "Starting CineCrop backend (port 8472) and frontend (port 5842)..."
	(cd $(BACKEND_DIR) && .venv/bin/uvicorn cinecrop.api.app:app --host 0.0.0.0 --port 8472 --reload) & \
	(cd $(FRONTEND_DIR) && npm --userconfig=/dev/null run dev) & \
	wait

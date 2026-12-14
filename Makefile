.PHONY: install test train serve
install:
	pip install -r requirements.txt
test:
	pytest -q
train:           ## download SemEval-2014 data, tune and compare models, save one pipeline per domain (needs torch for the BiLSTM row)
	PYTHONPATH=src python scripts/train.py --config configs/default.yaml --out results --artifacts artifacts
serve:           ## POST /analyze at http://localhost:8004
	uvicorn reviewinsights.api:app --app-dir src --port 8004

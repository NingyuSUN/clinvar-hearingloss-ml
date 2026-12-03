.PHONY: test validate syntax predict-test predict-demo

PYTHON ?= python3

test:
	$(PYTHON) -m pytest tests v2/tests -q

validate:
	$(PYTHON) tools/validate_public_artifacts.py

syntax:
	$(PYTHON) -c 'import ast; from pathlib import Path; files=[p for d in ("src","scripts","tools","tests","predict","experiments","v2") for p in Path(d).rglob("*.py") if ".venv" not in p.parts]; [ast.parse(p.read_text(encoding="utf-8"), filename=str(p)) for p in files]; print(f"parsed {len(files)} Python files")'

# Requires: pip install -r predict/requirements-inference.txt
predict-test:
	$(PYTHON) -m pytest tests/test_predict.py tests/test_stress.py tests/test_fuzz_inputs.py tests/test_render_variant_report.py -q

predict-demo:
	rm -rf artifacts/predict_demo
	$(PYTHON) predict/predict_variants.py --input predict/examples/input.csv --bundle predict/bundle --output artifacts/predict_demo
	$(PYTHON) predict/render_variant_report.py --predictions artifacts/predict_demo/predictions.jsonl --out artifacts/predict_demo/report.md
	@echo "Report written to artifacts/predict_demo/report.md"

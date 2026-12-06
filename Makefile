UV ?= uv

.PHONY: install corpus check serve ui validate evaluate report

install:
	$(UV) sync --all-extras

corpus: # downloads 24 public handbook pages and verifies their checksums
	$(UV) run python scripts/fetch_corpus.py

check:
	$(UV) run ruff check .
	$(UV) run ruff format --check .
	$(UV) run mypy
	$(UV) run pytest --cov --cov-fail-under=85

serve:
	$(UV) run research-briefing serve

ui:
	$(UV) run streamlit run app/streamlit_app.py

validate: # needs the corpus
	$(UV) run python evaluation/scripts/validate_tasks.py

evaluate: # about 80 to 150 model calls; needs BRIEFING_LLM_PROVIDER and BRIEFING_LLM_MODEL
	$(UV) run python evaluation/scripts/run_comparison.py

report:
	$(UV) run python evaluation/scripts/report.py

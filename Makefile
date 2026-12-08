# Rebuild report assets and the paper from committed results (no data download needed).
PY ?= python

.PHONY: assets sim-figures paper all clean
all: assets paper

assets:
	$(PY) scripts/10_report_assets.py

# needs data/processed (scripts 01, 05): forecast example, data/online/closed-loop figures
sim-figures:
	$(PY) scripts/04_forecast_figures.py
	$(PY) scripts/11_report_sim_figures.py

paper:
	cd report/paper && pdflatex -interaction=nonstopmode main.tex >/dev/null && pdflatex -interaction=nonstopmode main.tex | grep "Output written"

clean:
	rm -f report/paper/*.aux report/paper/*.log report/paper/*.out

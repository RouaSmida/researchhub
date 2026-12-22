# ResearchHub shortcuts. Run from the repository root.
PYTHON ?= .venv/bin/python
LATEX_DIR := docs/report/latex

.PHONY: help report report-figures demo-reset slides

help:
	@echo "make report      build docs/report/ResearchHub_Report.pdf (xelatex)"
	@echo "make report-figures  redraw the report charts for print (docs/figures/report/)"
	@echo "make demo-reset  put the three demo personas back in their demo state"
	@echo "make slides      build docs/slides/ResearchHub_Slides.pdf (xelatex, twice)"

# The report: latexmk when installed, otherwise three xelatex passes (table of contents, cross-references).
report:
	cd $(LATEX_DIR) && if command -v latexmk >/dev/null; then \
		latexmk -xelatex -interaction=nonstopmode -halt-on-error report.tex; \
	else \
		for pass in 1 2 3; do xelatex -interaction=nonstopmode -halt-on-error report.tex >/dev/null || { tail -40 report.log; exit 1; }; done; \
	fi
	cp $(LATEX_DIR)/report.pdf docs/report/ResearchHub_Report.pdf
	@$(PYTHON) $(LATEX_DIR)/body_pages.py $(LATEX_DIR)/report.aux
	@$(PYTHON) $(LATEX_DIR)/check_figures.py

# Report charts at their printed size (vector PDF). The screenshots come from `npm run report:screenshots` in frontend/.
report-figures:
	$(PYTHON) pipeline/report_figures.py

demo-reset:
	$(PYTHON) pipeline/seed_demo.py

# The slides: two xelatex passes (navigation and references), then fail on any overfull box.
slides:
	cd docs/slides && xelatex -interaction=nonstopmode -halt-on-error ResearchHub_Slides.tex >/dev/null \
		&& xelatex -interaction=nonstopmode -halt-on-error ResearchHub_Slides.tex >/dev/null
	@! grep -n "Overfull" docs/slides/ResearchHub_Slides.log || (echo "overfull boxes in the slides" && false)
	@echo "slides: docs/slides/ResearchHub_Slides.pdf ($$(pdfinfo docs/slides/ResearchHub_Slides.pdf | awk '/^Pages/ {print $$2}') pages, no overfull box)"

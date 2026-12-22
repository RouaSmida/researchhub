"""Checks the 7 pt rule: at its printed size, no text inside any figure of the report may be smaller than 7 pt.

    python docs/report/latex/check_figures.py        (also run by `make report`)

For every \\includegraphics in body.tex and appendix.tex it finds the printed width (\\linewidth is 17.0 cm
in a figure* and 8.2 cm in a one-column figure, or an explicit width in cm), then:
  - a chart of pipeline/report_figures.py: smallest font (pt, at the drawn width) x printed / drawn width,
    from docs/figures/report/figures.json;
  - a screenshot of frontend/e2e/report_screenshots.mjs: smallest font (CSS px) x printed width (pt) / crop
    width (CSS px), from docs/figures/report/screens/crops.json.
Any other image has no measurement and fails. Prints one line per figure and exits non-zero on a failure.
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIGURES = HERE.parents[1] / "figures" / "report"
FULL_CM, COLUMN_CM, MIN_PT = 17.0, 8.2, 7.0
PT_PER_CM = 72 / 2.54  # PostScript points, the unit of matplotlib font sizes

charts = json.loads((FIGURES / "figures.json").read_text())
screens = json.loads((FIGURES / "screens" / "crops.json").read_text())
charts_by_file = {entry["file"]: entry for entry in charts.values()}
screens_by_file = {entry["file"]: entry for entry in screens.values()}


def printed_width_cm(option: str, wide: bool) -> float:
    match = re.fullmatch(r"\s*([\d.]*)\s*\\(linewidth|textwidth|columnwidth)\s*", option)
    if match:
        factor = float(match.group(1) or 1)
        return factor * (FULL_CM if wide or match.group(2) == "textwidth" else COLUMN_CM)
    match = re.fullmatch(r"\s*([\d.]+)\s*cm\s*", option)
    if match:
        return float(match.group(1))
    raise ValueError(f"unsupported width {option!r}")


def figures_in(source: Path):
    text = source.read_text()
    for environment in re.finditer(r"\\begin\{(figure\*?)\}(.*?)\\end\{\1\}", text, re.S):
        wide = environment.group(1) == "figure*"
        label = re.search(r"\\label\{([^}]*)\}", environment.group(2))
        for image in re.finditer(r"\\includegraphics\[width=([^\]]*)\]\{([^}]*)\}", environment.group(2)):
            yield (label.group(1) if label else "?"), wide, image.group(1), image.group(2)


failures = []
for source in (HERE / "body.tex", HERE / "appendix.tex"):
    for label, wide, width_option, path in figures_in(source):
        width_cm = printed_width_cm(width_option, wide)
        relative = path.split("figures/report/")[-1]
        if relative in charts_by_file:
            entry = charts_by_file[relative]
            smallest = entry["min_font_pt"] * width_cm / entry["width_cm"]
            how = f"chart drawn at {entry['width_cm']} cm, smallest text {entry['min_font_pt']} pt"
        elif relative in screens_by_file:
            entry = screens_by_file[relative]
            smallest = entry["min_font_px"] * width_cm * PT_PER_CM / entry["css_width"]
            how = f"screenshot {entry['css_width']} css px wide, smallest text {entry['min_font_px']} px"
        else:
            smallest, how = 0.0, "not measured (not drawn by report_figures.py or report_screenshots.mjs)"
        status = "ok  " if smallest >= MIN_PT else "FAIL"
        if smallest < MIN_PT:
            failures.append(label)
        print(f"{status} {label:10s} {'figure*' if wide else 'figure '} {width_cm:4.1f} cm  smallest printed text {smallest:4.1f} pt  ({how})")

if failures:
    raise SystemExit(f"{len(failures)} figure(s) have text below {MIN_PT} pt: {', '.join(failures)}")
print(f"all figures: no text below {MIN_PT} pt at printed size")

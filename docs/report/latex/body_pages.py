"""Prints the real page count of the report body (Section 1 to the end of Section 12) and of the appendices.

Reads the absolute PDF page of the labels bodystart, bodyend and appendixstart (zref-abspage entries in
report.aux) and the total number of pages of the PDF next to it (pdfinfo). The appendices are the last
part of the document, so they end on the last PDF page. Fails if the body exceeds 15 pages or the
appendices exceed 3 pages.
"""
import re
import subprocess
import sys
from pathlib import Path

aux = Path(sys.argv[1] if len(sys.argv) > 1 else "report.aux")
text = aux.read_text()


def absolute_page(label: str) -> int:
    """Absolute (1-based) PDF page on which a \\zlabel was placed."""
    match = re.search(r"\\zref@newlabel\{" + label + r"\}\{.*?\\abspage\{(\d+)\}", text)
    if not match:
        raise SystemExit(f"label {label} not found in {aux}")
    return int(match.group(1))


pdf = aux.with_suffix(".pdf")
info = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True).stdout
total_pages = int(re.search(r"Pages:\s+(\d+)", info).group(1))

body_start, body_end = absolute_page("bodystart"), absolute_page("bodyend")
appendix_start = absolute_page("appendixstart")
body_pages = body_end - body_start + 1
appendix_pages = total_pages - appendix_start + 1

print(
    f"body: {body_pages} pages (PDF pages {body_start}-{body_end}); "
    f"appendices: {appendix_pages} pages (PDF pages {appendix_start}-{total_pages}); PDF: {total_pages} pages"
)
if body_pages > 15:
    raise SystemExit("the body is over the 15-page limit")
if appendix_pages > 3:
    raise SystemExit("the appendices are over the 3-page limit")

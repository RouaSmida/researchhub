"""Draws the Assistant's orchestration diagram: docs/figures/agent.pdf and the report's docs/figures/report/agent.pdf.

Same print rules and helpers as pipeline/report_figures.py (TeX Gyre Pagella, 8-8.5 pt, boxes that
refuse overflowing text, the Annotated preprint colours), so it sits next to the architecture figure.

    python -m pipeline.agent_figure
"""

from __future__ import annotations

import json

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from pipeline.report_figures import (
    ANNOTATION, CM, FULL_CM, INK_SOFT, JOURNAL, OUT, PAPER, ROOT, SMALL_PT, arrow, box, plt, save, set_style,
    smallest_font,
)

OUTPUT = ROOT / "docs" / "figures" / "agent.pdf"


def dashed_arrow(ax, start: tuple, end: tuple, color: str = ANNOTATION) -> None:
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=7, color=color, linewidth=0.9,
                                 linestyle=(0, (3, 2)), shrinkA=0, shrinkB=0))


def label(ax, x: float, y: float, text: str, ha: str = "left", color: str = INK_SOFT) -> None:
    ax.text(x, y, text, fontsize=SMALL_PT, style="italic", color=color, ha=ha, va="center")


def main() -> None:
    set_style()
    width, height = FULL_CM, 8.4
    fig = plt.figure(figsize=(width * CM, height * CM))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.set_axis_off()

    # Frame of the agent turn (left + middle columns) and of the tools (right column).
    ax.add_patch(FancyBboxPatch((0.05, 0.05), 9.8, height - 0.1, boxstyle="round,pad=0,rounding_size=0.12",
                                facecolor=PAPER, edgecolor=JOURNAL, linewidth=1.0))
    ax.text(0.25, height - 0.22, "One turn of the Assistant (engine/agent.py)", fontsize=8.5, color=JOURNAL, va="top")
    ax.add_patch(FancyBboxPatch((11.2, 0.05), 5.75, height - 0.1, boxstyle="round,pad=0,rounding_size=0.12",
                                facecolor=PAPER, edgecolor=ANNOTATION, linewidth=1.0))
    ax.text(11.4, height - 0.22, "Tools: live engine and database", fontsize=8.5, color=ANNOTATION, va="top")

    # Left column: request, fallback.
    left_x, left_w = 0.3, 4.3
    box(ax, left_x, 6.2, left_w, 1.6, "Question",
        ["Assistant drawer (top-bar button, Ctrl+J) or \u201cAsk about this paper\u201d"])
    box(ax, left_x, 4.0, left_w, 1.6, "POST /api/v1/chat",
        ["JWT login, 10 requests per minute", "the last 6 messages as context"])
    box(ax, left_x, 0.3, left_w, 2.3, "Fallback: extractive mode",
        ["No key, quota (429) or API error: keyword rules pick the tool, the answer quotes the best "
         "sentences with their [P<id>]"], edge=ANNOTATION)
    arrow(ax, (left_x + left_w / 2, 6.2), (left_x + left_w / 2, 5.6))
    dashed_arrow(ax, (left_x + left_w / 2, 4.0), (left_x + left_w / 2, 2.6))
    label(ax, left_x + left_w / 2 + 0.12, 3.3, "LLM unavailable", color=ANNOTATION)

    # Middle column: LLM, post-check, answer.
    mid_x, mid_w = 5.05, 4.55
    box(ax, mid_x, 5.2, mid_w, 2.6, "LLM: Gemini 3.5 Flash-Lite",
        ["Answers only from tool results and cites every claim as [P<id>]; says so when the papers "
         "do not answer", "First call must use a tool; at most 4 tool calls"], edge=JOURNAL)
    box(ax, mid_x, 2.6, mid_w, 2.1, "Citation post-check",
        ["Keeps [P<id>] only for papers a tool returned in this turn, removes the others, flags an "
         "answer with no citation"])
    box(ax, mid_x, 0.3, mid_w, 1.8, "Answer and Sources",
        ["Title, year, authors of each cited paper; saved in chat_messages (deletable)"])
    arrow(ax, (left_x + left_w, 4.8), (mid_x, 5.9))
    arrow(ax, (mid_x + mid_w / 2, 5.2), (mid_x + mid_w / 2, 4.7))
    arrow(ax, (mid_x + mid_w / 2, 2.6), (mid_x + mid_w / 2, 2.1))
    dashed_arrow(ax, (left_x + left_w, 1.2), (mid_x, 1.2))

    # Right column: the five tools, joined by a bracket the LLM talks to.
    tools = [("search_papers(query, filters)", "BM25 + SPECTER2 adhoc_query, RRF, top 8; all papers or library"),
             ("recommend(mode, strategy, k)", "the hybrid recommender, e.g. discovery mode"),
             ("explain(paper_id)", "rule evidence and the contribution bar"),
             ("get_profile()", "keywords, topics, Bubble Meter"),
             ("get_trends(subfield)", "subfield growth by publication year")]
    tool_x, tool_w, tool_h, gap = 11.75, 5.0, 1.38, 0.14
    top = height - 0.6
    for index, (title, line) in enumerate(tools):
        box(ax, tool_x, top - tool_h - index * (tool_h + gap), tool_w, tool_h, title, [line])
    bottom = top - len(tools) * tool_h - (len(tools) - 1) * gap
    if bottom < 0.3:
        raise ValueError("the tool column does not fit")
    bracket_x = 11.45
    ax.plot([bracket_x, bracket_x], [bottom + tool_h / 2, top - tool_h / 2], color=INK_SOFT, linewidth=0.9)
    for index in range(len(tools)):
        y = top - tool_h / 2 - index * (tool_h + gap)
        ax.plot([bracket_x, tool_x], [y, y], color=INK_SOFT, linewidth=0.9)
    arrow(ax, (mid_x + mid_w, 7.0), (bracket_x, 7.0), both=True)
    label(ax, 10.52, 7.28, "call", ha="center")
    label(ax, 10.52, 6.72, "result", ha="center")
    label(ax, 10.52, 6.32, "each call", ha="center")
    label(ax, 10.52, 6.02, "logged", ha="center")

    fig.savefig(OUTPUT)
    size = fig.get_size_inches() / CM
    print(f"{OUTPUT.relative_to(ROOT)}  {size[0]:.1f} x {size[1]:.1f} cm   smallest text {smallest_font(fig)} pt")
    # The report's copy, registered in figures.json so check_figures.py can verify the 7 pt rule.
    registry_file = OUT / "figures.json"
    registry = json.loads(registry_file.read_text()) if registry_file.exists() else {}
    save(fig, "agent", registry)
    registry_file.write_text(json.dumps(registry, indent=2))


if __name__ == "__main__":
    main()

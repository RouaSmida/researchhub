"""Draws every chart of the technical report for print, at its final printed size, as vector PDF.

    python pipeline/report_figures.py              # all figures
    python pipeline/report_figures.py map mmr      # only some (names below)

Output: docs/figures/report/<name>.pdf and docs/figures/report/figures.json (width, height and the smallest
font size of each figure, read by docs/report/latex/check_figures.py).

Every figure is drawn at the width it is printed at, so a font size here is the printed font size:
one column = 8.2 cm (two-column A4, 2 cm margins, 0.6 cm gap), full text width = 17.0 cm.
Fonts are TeX Gyre Pagella (the report's body font) at 8-9 pt, never below 7.5 pt. There are no titles
inside the images: the LaTeX caption is the title.

The numbers come from the same files as the notebooks, so no value changes:
  reports/metrics_test.json        test results with CIs, segments           (notebook 04)
  reports/metrics_val.json         MMR curve                                  (notebook 02)
  reports/performance.json         scalability                                (notebook 04)
  artifacts/insights/research_map.json   UMAP coordinates of all papers       (Insights page)
  data/processed/*.parquet and artifacts/tfidf_*   EDA: library size, popularity, keywords, tags (notebook 01)
The screenshots of the report are taken by frontend/e2e/report_screenshots.mjs; this script only
assembles the XAI Lab crop from its two halves.
"""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from matplotlib.text import Text  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures" / "report"
SCREENS = OUT / "screens"
CM = 1 / 2.54
COLUMN_CM, FULL_CM = 8.2, 17.0

# Report theme ("Annotated preprint"): ink, journal blue, annotation brick, thin grey rules.
INK, INK_SOFT, RULE, GRID = "#1a1a1a", "#555555", "#b9b5ab", "#e8e6e1"
JOURNAL, ANNOTATION, PAPER = "#1F3A5F", "#8A3B2E", "#FAFAF8"
# One fixed colour per strategy: the app's contribution-bar colours (checked for colour-blind separation),
# greys for the baselines, near-black for the hybrid. Strategies are also named on the axes or in a legend.
STRATEGY_COLORS = {"Random": "#b9b5ab", "MostPopular": "#7a766d", "TF-IDF": "#359090", "SPECTER2": "#be862e",
                   "ItemKNN": "#365da5", "ALS": "#9d3d6d", "Hybrid": INK}
STRATEGIES = list(STRATEGY_COLORS)
# Research Map: the app's field palette (frontend/src/index.css, --cat-1 ... --cat-other).
FIELD_COLORS = ["#0b5394", "#e69f00", "#007a5c", "#c47ba8", "#a23c00", "#56b4e9", "#cfcbc2"]

BASE_PT, SMALL_PT = 8.5, 7.5


def set_style() -> None:
    """Pagella from the TeX installation, thin recessive axes, no titles."""
    for style in ("regular", "bold", "italic"):
        path = subprocess.run(["kpsewhich", f"texgyrepagella-{style}.otf"], capture_output=True, text=True).stdout.strip()
        if path:
            font_manager.fontManager.addfont(path)
    plt.rcParams.update({
        "font.family": "TeX Gyre Pagella", "font.size": BASE_PT, "pdf.fonttype": 3,
        "axes.labelsize": BASE_PT, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.edgecolor": RULE, "axes.linewidth": 0.6, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK_SOFT, "ytick.color": INK_SOFT, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
        "lines.linewidth": 1.6, "legend.frameon": False, "figure.dpi": 150,
        "savefig.facecolor": "white", "mathtext.fontset": "custom", "mathtext.rm": "TeX Gyre Pagella",
        "mathtext.it": "TeX Gyre Pagella:italic", "mathtext.cal": "TeX Gyre Pagella:italic",
    })


def new_figure(width_cm: float, height_cm: float, **kwargs):
    return plt.subplots(figsize=(width_cm * CM, height_cm * CM), layout="constrained", **kwargs)


def smallest_font(fig) -> float:
    sizes = [text.get_fontsize() for text in fig.findobj(Text) if text.get_visible() and text.get_text().strip()]
    return round(min(sizes), 2)


def save(fig, name: str, registry: dict) -> None:
    """Saves at the exact figure size (no tight bounding box, so the printed width is the drawn width)."""
    fig.savefig(OUT / f"{name}.pdf")
    width, height = (round(value / CM, 2) for value in fig.get_size_inches())
    registry[name] = {"file": f"{name}.pdf", "width_cm": width, "height_cm": height, "min_font_pt": smallest_font(fig)}
    plt.close(fig)
    print(f"{name:20s} {width:5.1f} x {height:4.1f} cm   smallest text {registry[name]['min_font_pt']} pt")


def read_json(relative: str) -> dict:
    return json.loads((ROOT / relative).read_text())


def ci(value: dict) -> tuple[float, float, float]:
    return value["mean"], value["mean"] - value["ci_low"], value["ci_high"] - value["mean"]


# ------------------------------------------------------------------------------------------------ EDA (§3)
def eda_tables():
    processed = ROOT / "data" / "processed"
    interactions = pd.read_parquet(processed / "interactions.parquet")
    papers = pd.read_parquet(processed / "papers.parquet")
    library_size = interactions.groupby("user_id").size()
    popularity = interactions.groupby("paper_id").size().reindex(papers["paper_id"], fill_value=0)
    return library_size, popularity


def fig_library_size(registry: dict) -> None:
    library_size, _ = eda_tables()
    fig, ax = new_figure(COLUMN_CM, 4.6)
    bins = np.logspace(np.log10(library_size.min()), np.log10(library_size.max() + 1), 32)
    ax.hist(library_size, bins=bins, color=JOURNAL, edgecolor="white", linewidth=0.4)
    ax.set_xscale("log")
    ax.set_xticks([10, 20, 50, 100, 200, 400], ["10", "20", "50", "100", "200", "400"])
    ax.minorticks_off()
    median = library_size.median()
    ax.axvline(median, color=ANNOTATION, linestyle="--", linewidth=1.0)
    ax.annotate(f"median {median:.0f}", xy=(median, 0.93), xycoords=("data", "axes fraction"), xytext=(4, 0),
                textcoords="offset points", color=ANNOTATION, fontsize=8, va="top")
    ax.set_xlabel("papers in the library (log scale)")
    ax.set_ylabel("researchers")
    ax.grid(axis="x", visible=False)
    save(fig, "eda_library_size", registry)


def fig_popularity(registry: dict) -> None:
    _, popularity = eda_tables()
    ranked = popularity.sort_values(ascending=False).to_numpy()
    total = ranked.sum()
    fig, ax = new_figure(COLUMN_CM, 4.6)
    ax.plot(np.arange(1, len(ranked) + 1), ranked, color=JOURNAL, linewidth=1.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    for fraction, label, side in ((0.01, "top 1%", -1), (0.10, "top 10%", 1)):
        k = int(round(fraction * len(ranked)))
        ax.axvline(k, color=ANNOTATION, linestyle="--", linewidth=1.0)
        ax.annotate(f"{label}:\n{ranked[:k].sum() / total:.0%} of saves", xy=(k, 0.97), xycoords=("data", "axes fraction"),
                    xytext=(4 * side, 0), textcoords="offset points", color=ANNOTATION, fontsize=8, va="top",
                    ha="left" if side > 0 else "right")
    ax.set_xlabel("paper rank by number of savers (log)")
    ax.set_ylabel("researchers who saved it")
    save(fig, "eda_popularity", registry)


def fig_keywords_vs_tags(registry: dict) -> None:
    import joblib
    from scipy import sparse

    processed = ROOT / "data" / "processed"
    matrix = sparse.load_npz(ROOT / "artifacts" / "tfidf_matrix.npz").tocsr()
    terms = joblib.load(ROOT / "artifacts" / "tfidf_vectorizer.joblib").get_feature_names_out()
    keywords = pd.DataFrame({"keyword": terms, "weight": np.asarray(matrix.mean(axis=0)).ravel()}).nlargest(25, "weight")
    tags = pd.read_parquet(processed / "tags.parquet")
    item_tags = pd.read_parquet(processed / "item_tags.parquet")
    tag_freq = (item_tags.groupby("tag_id").size().rename("papers").to_frame()
                .join(tags.set_index("tag_id")).sort_values("papers", ascending=False).head(25))
    common = set(keywords["keyword"]) & set(tag_freq["tag"])

    fig, axes = new_figure(COLUMN_CM, 10.2, ncols=2)
    panels = [(axes[0], keywords["keyword"], keywords["weight"], "mean TF-IDF weight"),
              (axes[1], tag_freq["tag"], tag_freq["papers"], "papers with the tag")]
    for ax, labels, values, xlabel in panels:
        labels, values = list(labels)[::-1], list(values)[::-1]
        colors = [ANNOTATION if label in common else JOURNAL for label in labels]
        ax.barh(range(len(labels)), values, color=colors, height=0.72)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_ylim(-0.6, len(labels) - 0.4)
        ax.tick_params(axis="y", length=0, labelsize=SMALL_PT)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(2))
        ax.set_xlabel(xlabel, fontsize=8)
        ax.grid(axis="y", visible=False)
    axes[0].xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.3f"))
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=ANNOTATION)], labels=["in both top-25 lists"],
               loc="outside lower center", fontsize=8)
    save(fig, "eda_keywords_vs_tags", registry)


# ------------------------------------------------------------------------------------------------ results (§7)
def fig_test_main(registry: dict) -> None:
    warm = read_json("reports/metrics_test.json")["warm"]
    fig, axes = new_figure(FULL_CM, 5.0, ncols=2, sharey=True)
    for ax, metric in zip(axes, ("NDCG@10", "Recall@10")):
        for row, name in enumerate(STRATEGIES):
            mean, low, high = ci(warm[name][metric])
            color = STRATEGY_COLORS[name]
            ax.errorbar(mean, row, xerr=[[low], [high]], fmt="o", color=color, ecolor=color, elinewidth=1.8,
                        capsize=2.5, markersize=4.5)
            ax.annotate(f"{mean:.3f}", (mean + high, row), xytext=(5, 0), textcoords="offset points", va="center",
                        fontsize=8, fontweight="bold" if name == "Hybrid" else "normal")
        ax.set_xlim(0, 0.31)
        ax.set_xticks([0, 0.1, 0.2, 0.3])
        ax.set_xlabel(f"test {metric}, mean and 95% bootstrap interval")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(STRATEGIES)), STRATEGIES)
    axes[0].tick_params(axis="y", length=0, labelsize=BASE_PT)
    axes[0].invert_yaxis()
    save(fig, "test_main", registry)


def fig_segments(registry: dict) -> None:
    segments = read_json("reports/metrics_test.json")["segments"]
    quartiles = segments["library_quartiles"]
    names = list(segments["by_strategy"])
    fig, axes = new_figure(FULL_CM, 5.4, ncols=2, width_ratios=[1.55, 1])
    x = np.arange(len(quartiles))
    for offset, name in zip((-0.1, 0, 0.1), names):
        values = segments["by_strategy"][name]["library_quartiles"]
        means = [v["mean"] for v in values]
        errors = [[v["mean"] - v["ci_low"] for v in values], [v["ci_high"] - v["mean"] for v in values]]
        axes[0].errorbar(x + offset, means, yerr=errors, color=STRATEGY_COLORS[name], marker="o", markersize=4,
                         capsize=2.5, linewidth=1.6, label=name)
    axes[0].set_xticks(x, [f"{q['quartile']}: {q['library_size_min']}–{q['library_size_max']}" for q in quartiles])
    axes[0].set_xlabel("library size quartile (train + validation papers per user)")
    axes[0].set_ylabel("test NDCG@10")
    axes[0].set_ylim(bottom=0)
    width = 0.25
    for position, name in enumerate(names):
        for group, key in enumerate(("head", "tail")):
            mean, low, high = ci(segments["by_strategy"][name][key])
            axes[1].bar(group + (position - 1) * (width + 0.03), mean, width, color=STRATEGY_COLORS[name],
                        yerr=[[low], [high]], capsize=2, ecolor=INK_SOFT, error_kw={"elinewidth": 0.8})
    axes[1].set_xticks([0, 1], ["head: 20% most-saved", "tail: the other 80%"])
    axes[1].set_xlabel("popularity of the held-out paper")
    axes[1].set_ylim(bottom=0)
    for ax in axes:
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        ax.grid(axis="x", visible=False)
    handles = [plt.Line2D([], [], color=STRATEGY_COLORS[name], marker="o", markersize=4) for name in names]
    fig.legend(handles, names, loc="outside lower center", ncols=len(names))
    save(fig, "segments", registry)


def fig_mmr(registry: dict) -> None:
    report = read_json("reports/metrics_val.json")
    centred = pd.DataFrame(report["mmr_curve"]).set_index("lambda")
    raw = pd.DataFrame(report["mmr_curve_raw_cosine"]).set_index("lambda")
    interest = report["warm_val"]["Hybrid"]
    fig, axes = new_figure(FULL_CM, 5.0, ncols=3)
    for ax, (column, label) in zip(axes, [("NDCG@10", "validation NDCG@10"), ("diversity@10", "intra-list diversity"),
                                          ("coverage@10", "catalogue coverage")]):
        ax.plot(centred.index, centred[column], color=JOURNAL, marker="o", markersize=3.5)
        ax.plot(raw.index, raw[column], color=ANNOTATION, marker="o", markersize=3.5)
        value = interest[column]["mean"] if isinstance(interest[column], dict) else interest[column]
        ax.axhline(value, color=INK_SOFT, linewidth=1.0, linestyle="--")
        ax.set_xlim(1.03, 0.37)
        ax.set_xticks([1.0, 0.8, 0.6, 0.4])
        ax.set_xlabel("λ  (1.0 = pure relevance)")
        ax.set_ylabel(label)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
    handles = [plt.Line2D([], [], color=JOURNAL, marker="o", markersize=3.5),
               plt.Line2D([], [], color=ANNOTATION, marker="o", markersize=3.5),
               plt.Line2D([], [], color=INK_SOFT, linestyle="--", linewidth=1.0)]
    fig.legend(handles, ["diversity mode, centred cosine (used)", "diversity mode, raw cosine",
                         "interest mode (no MMR)"], loc="outside lower center", ncols=3)
    save(fig, "mmr_tradeoff", registry)


def fig_scalability(registry: dict) -> None:
    scale = read_json("reports/performance.json")["scalability"]
    records = []
    for point in scale["points"]:
        for model, measures in point["models"].items():
            records.append({"axis": point["axis"], "fraction": point["fraction"], "model": model} | measures)
    points = pd.DataFrame(records)
    models = ["TF-IDF", "SPECTER2", "ItemKNN", "ALS", "Hybrid"]
    measures = [("fit_seconds", "fit time (s)", True), ("score_ms_mean", "scoring, ms per user", True),
                ("memory_mb", "memory (MB)", True), ("val_ndcg@10", "val. NDCG@10", False)]
    fig, axes = new_figure(FULL_CM, 8.2, nrows=2, ncols=4)
    for row, axis in enumerate(("users", "papers")):
        for col, (measure, label, log) in enumerate(measures):
            ax = axes[row, col]
            for model in models:
                data = points[(points["axis"] == axis) & (points["model"] == model)].dropna(subset=[measure])
                if data.empty:
                    continue
                ax.plot(data["fraction"] * 100, data[measure], color=STRATEGY_COLORS[model], marker="o", markersize=3)
            ax.set_xticks([25, 50, 75, 100])
            ax.set_xlabel(f"% of {axis}")
            ax.set_ylabel(label)
            if log:
                ax.set_yscale("log")
                ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(numticks=4))
                ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            else:
                ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
    handles = [plt.Line2D([], [], color=STRATEGY_COLORS[model], marker="o", markersize=3) for model in models]
    fig.legend(handles, models, loc="outside lower center", ncols=len(models))
    save(fig, "scalability", registry)


# ------------------------------------------------------------------------------------------------ map and architecture
def fig_research_map(registry: dict) -> None:
    data = read_json("artifacts/insights/research_map.json")
    x, y, group = np.array(data["x"]), np.array(data["y"]), np.array(data["field"])
    fig = plt.figure(figsize=(FULL_CM * CM, 8.0 * CM))
    ax = fig.add_axes((0.005, 0.01, 0.62, 0.98))
    order = np.argsort(group == len(FIELD_COLORS) - 1)[::-1]  # "Other fields" first, so the named fields stay on top
    colors = np.array(FIELD_COLORS)[group[order]]
    ax.scatter(x[order], y[order], s=0.35, c=colors, linewidths=0)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_axis_off()
    legend = fig.add_axes((0.65, 0.12, 0.34, 0.8))
    legend.set_axis_off()
    for row, entry in enumerate(data["legend"]):
        top = 0.95 - row * 0.115
        legend.scatter([0.03], [top], s=28, color=FIELD_COLORS[entry["group"]], transform=legend.transAxes)
        name = "\n".join(textwrap.wrap(entry["name"], 30))
        legend.text(0.09, top, name, fontsize=8, va="center", transform=legend.transAxes)
        legend.text(1.0, top, f"{entry['n_papers']:,}", fontsize=8, va="center", ha="right", color=INK_SOFT,
                    transform=legend.transAxes)
    legend.text(0.0, 0.95 - len(data["legend"]) * 0.115 + 0.02,
                f"{len(x):,} papers; UMAP of mean-centred\nSPECTER2 vectors (seed {data['random_state']})",
                fontsize=SMALL_PT, color=INK_SOFT, va="top", transform=legend.transAxes)
    save(fig, "research_map", registry)


def text_width_cm(ax, text: str, size: float, bold: bool = False) -> float:
    """Printed width of a text, measured by the renderer (the figure is drawn at its printed size)."""
    probe = ax.text(0, 0, text, fontsize=size, fontweight="bold" if bold else "normal")
    width = probe.get_window_extent(ax.figure.canvas.get_renderer()).width / ax.figure.dpi * 2.54
    probe.remove()
    return width


def wrap_to_width(ax, line: str, size: float, max_cm: float) -> list[str]:
    """Greedy word wrap with measured widths, so no line leaves its box."""
    rows, current = [], ""
    for word in line.split():
        candidate = f"{current} {word}".strip()
        if current and text_width_cm(ax, candidate, size) > max_cm:
            rows.append(current)
            current = word
        else:
            current = candidate
    return rows + [current]


LINE_CM = SMALL_PT * 1.3 * 0.03528  # one description line


def box(ax, x: float, y: float, w: float, h: float, title: str, lines: list[str], edge: str = RULE) -> None:
    """A rounded box (coordinates in cm, y = bottom) with a title and wrapped description lines.

    Raises if the title or the text does not fit, so the figure can never be printed with overflowing text."""
    inner = w - 0.3
    if text_width_cm(ax, title, 8.5, bold=True) > inner:
        raise ValueError(f"box title too wide: {title!r}")
    wrapped = [row for line in lines for row in wrap_to_width(ax, line, SMALL_PT, inner)]
    needed = 0.17 + 0.42 + len(wrapped) * LINE_CM + 0.1
    if needed > h + 1e-6:
        raise ValueError(f"box {title!r} needs {needed:.2f} cm, has {h:.2f} cm")
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08", facecolor="white",
                                edgecolor=edge, linewidth=0.8))
    ax.text(x + 0.15, y + h - 0.17, title, fontsize=8.5, va="top", fontweight="bold", color=INK)
    ax.text(x + 0.15, y + h - 0.59, "\n".join(wrapped), fontsize=SMALL_PT, va="top", color=INK_SOFT, linespacing=1.3)


def arrow(ax, start: tuple, end: tuple, both: bool = False, path: str = "arc3") -> None:
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="<|-|>" if both else "-|>", mutation_scale=7,
                                 color=INK_SOFT, linewidth=0.9, connectionstyle=path, shrinkA=0, shrinkB=0))


def fig_architecture(registry: dict) -> None:
    """Component diagram, drawn for the full text width (replaces docs/figures/architecture.svg in the report)."""
    width, height = FULL_CM, 8.8
    fig = plt.figure(figsize=(width * CM, height * CM))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.set_axis_off()
    for x, w, color, label in ((0.05, 11.35, JOURNAL, "Online: docker compose (web, api, db)"),
                               (11.65, 5.3, ANNOTATION, "Offline: pipeline/, run once")):
        ax.add_patch(FancyBboxPatch((x, 0.05), w, height - 0.1, boxstyle="round,pad=0,rounding_size=0.12",
                                    facecolor=PAPER, edgecolor=color, linewidth=1.0))
        ax.text(x + 0.2, height - 0.22, label, fontsize=8.5, color=color, va="top")
    # Row 1: browser -> nginx -> FastAPI.
    top1, h1 = height - 0.7, 2.1
    box(ax, 0.3, top1 - h1, 3.4, h1, "Browser", ["Feed, paper page, search, library, profile, XAI Lab, Insights, "
                                                  "Assistant"])
    box(ax, 4.15, top1 - h1, 3.3, h1, "web: nginx", ["Serves the React app and forwards /api over HTTP"])
    box(ax, 7.9, top1 - h1, 3.3, h1, "api: FastAPI", ["REST /api/v1: JWT accounts, papers, recommendations, "
                                                       "explanations, chat"])
    arrow(ax, (3.7, top1 - h1 / 2), (4.15, top1 - h1 / 2))
    arrow(ax, (7.45, top1 - h1 / 2), (7.9, top1 - h1 / 2))
    # Row 2: engine and database.
    top2, h2 = top1 - h1 - 0.5, 2.85
    box(ax, 0.3, top2 - h2, 7.15, h2, "engine/: loaded once, in memory",
        ["1. Candidates: TF-IDF, SPECTER2, item-KNN, ALS", "2. Hybrid: weighted sum of the four scores",
         "3. Re-rank for the chosen mode (5 modes)", "4. Explain: rules backed by evidence",
         "5. Assistant: BM25 + SPECTER2 search, 5 agent tools",
         "Scores saved vectors only: no training online"], edge=JOURNAL)
    box(ax, 7.9, top2 - h2, 3.3, h2, "db: PostgreSQL 16",
        ["Papers, tags, topics, authors, venue ranks; accounts, libraries; votes, ratings, chats"])
    arrow(ax, (9.55, top1 - h1), (9.55, top2), both=True)
    arrow(ax, (8.3, top1 - h1), (6.6, top2))
    # Row 3: the external LLM (left) and the files read at start (right).
    top3, h3 = top2 - h2 - 0.6, 1.4
    box(ax, 0.3, top3 - h3, 3.4, h3, "LLM API (external)", ["Gemini, called by the Assistant only"], edge=ANNOTATION)
    arrow(ax, (2.0, top2 - h2), (2.0, top3), both=True)
    box(ax, 4.15, top3 - h3, 5.75, h3, "artifacts/, data/, reports/", ["Models, vectors and splits, mounted read-only"])
    arrow(ax, (5.8, top3), (5.8, top2 - h2))
    ax.text(5.95, (top3 + top2 - h2) / 2, "read at start", fontsize=SMALL_PT, style="italic", color=INK_SOFT, va="center")
    # Offline column.
    steps = [("CiteULike-a", "5,551 researchers, 16,980 papers"),
             ("load_raw.py, split.py", "clean tables, frozen split"),
             ("enrich_openalex.py", "years, authors, venues, topics"),
             ("build_embeddings.py", "SPECTER2 vectors, FAISS index"),
             ("build_openalex.py", "topics, trends, cited-by links"),
             ("evaluate.py", "fits, tunes, compares models")]
    step_h, gap, x0, w0 = 1.05, 0.17, 11.85, 4.9
    first_top = height - 0.6
    for index, (title, line) in enumerate(steps):
        bottom = first_top - step_h - index * (step_h + gap)
        box(ax, x0, bottom, w0, step_h, title, [line])
        if index:
            arrow(ax, (x0 + w0 / 2, bottom + step_h + gap), (x0 + w0 / 2, bottom + step_h))
    last_bottom = first_top - step_h - (len(steps) - 1) * (step_h + gap)
    writes_y = top3 - h3 / 2
    arrow(ax, (x0, writes_y), (9.9, writes_y))
    ax.text(10.65, writes_y + 0.08, "writes", fontsize=SMALL_PT, style="italic", color=INK_SOFT, va="bottom", ha="center")
    ax.text(16.75, 0.2, "uses the same engine/ code as the API", fontsize=SMALL_PT, style="italic", color=INK_SOFT,
            ha="right", va="bottom")
    if last_bottom < 0.55:
        raise ValueError("the offline column does not fit")
    save(fig, "architecture", registry)


# ------------------------------------------------------------------------------------------------ screenshots
def fade_bottom(image, height_px: int):
    """Fades the last rows to white, so a crop that ends inside a list does not end on half a line of text."""
    from PIL import Image

    mask = Image.new("L", image.size, 0)
    for row in range(height_px):
        value = int(255 * (row + 1) / height_px)
        mask.paste(value, (0, image.height - height_px + row, image.width, image.height - height_px + row + 1))
    return Image.composite(Image.new("RGB", image.size, "white"), image.convert("RGB"), mask)


def compose_xai(registry: dict) -> None:
    """Joins the two XAI Lab crops (TF-IDF + SPECTER2, ALS + Hybrid) with a marked gap for the ItemKNN column,
    and fades the bottom of the XAI and paper-page crops (the lists and the abstract continue below)."""
    from PIL import Image, ImageDraw

    crops_file = SCREENS / "crops.json"
    if not crops_file.exists():
        print("screenshots not taken yet: run `npm run report:screenshots` in frontend/")
        return
    crops = json.loads(crops_file.read_text())
    left, right = Image.open(SCREENS / "xai_left.png"), Image.open(SCREENS / "xai_right.png")
    scale = crops["xai_left"]["device_scale"]
    gap = 24 * scale
    canvas = Image.new("RGB", (left.width + gap + right.width, max(left.height, right.height)), "white")
    canvas.paste(left, (0, 0))
    canvas.paste(right, (left.width + gap, 0))
    draw = ImageDraw.Draw(canvas)
    middle = left.width + gap // 2
    for y in range(0, canvas.height, 10 * scale):
        draw.line([(middle, y), (middle, y + 5 * scale)], fill=RULE, width=scale)
    fade_bottom(canvas, 28 * scale).save(SCREENS / "xai_lab.png")
    paper = Image.open(SCREENS / "paper_page.png")
    fade_bottom(paper, 10 * scale).save(SCREENS / "paper_page_print.png")
    crops["paper_page_print"] = dict(crops["paper_page"], file="screens/paper_page_print.png")
    crops["xai_lab"] = {"file": "screens/xai_lab.png", "css_width": crops["xai_left"]["css_width"] + 24 + crops["xai_right"]["css_width"],
                        "css_height": max(crops["xai_left"]["css_height"], crops["xai_right"]["css_height"]),
                        "min_font_px": min(crops["xai_left"]["min_font_px"], crops["xai_right"]["min_font_px"]),
                        "smallest_text": crops["xai_left"]["smallest_text"], "device_scale": scale}
    crops_file.write_text(json.dumps(crops, indent=2))
    print(f"{'xai_lab (screenshot)':20s} {crops['xai_lab']['css_width']} css px wide, smallest text {crops['xai_lab']['min_font_px']} px")


FIGURES = {"library": fig_library_size, "popularity": fig_popularity, "keywords": fig_keywords_vs_tags,
           "test": fig_test_main, "segments": fig_segments, "mmr": fig_mmr, "scalability": fig_scalability,
           "map": fig_research_map, "architecture": fig_architecture, "xai": compose_xai}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    set_style()
    registry_file = OUT / "figures.json"
    registry = json.loads(registry_file.read_text()) if registry_file.exists() else {}
    for name in sys.argv[1:] or FIGURES:
        FIGURES[name](registry)
    registry_file.write_text(json.dumps(registry, indent=2))


if __name__ == "__main__":
    main()

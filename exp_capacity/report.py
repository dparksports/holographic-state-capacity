"""Figures and the results page, generated from a finished run's trials.csv and summary.json."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402  (the backend has to be set before pyplot is imported)

from .experiment import ARMS, GEOMETRIES  # noqa: E402

COLORS = {"softmax": "#1f77b4", "linear": "#2ca02c", "hrr": "#d62728", "fhrr": "#9467bd"}
ERROR_FLOOR = 3e-4      # below one miss in the whole grid: a clean point


def load_run(results_dir) -> tuple:
    """Return (directory, summary by condition, run metadata, config)."""
    directory = Path(results_dir)
    with open(directory / "trials.csv", newline="") as handle:
        _ = list(csv.DictReader(handle))  # fails early when the run is incomplete
    data = json.loads((directory / "summary.json").read_text())
    config = json.loads((directory / "config.json").read_text())
    meta = {key: value for key, value in data.items() if key != "summary"}
    return directory, data["summary"], meta, config


def _points(summary: dict, arm: str, geometry: str, dim: int) -> list:
    return summary["%s/%s/%d" % (arm, geometry, dim)]["points"]


def _panels(geometries, height=4.3):
    figure, axes = plt.subplots(1, len(geometries), figsize=(4.5 * len(geometries), height), sharey=True, squeeze=False)
    return figure, axes[0]


def _log_axes(ax):
    ax.set_xscale("log")
    ax.grid(True, which="major", alpha=0.25)


def _save(figure, path: Path):
    figure.tight_layout()
    figure.savefig(path.with_suffix(".svg"))
    figure.savefig(path.with_suffix(".png"), dpi=160)
    plt.close(figure)


def plot_recall(summary: dict, dim: int, geometries: tuple, path: Path) -> None:
    """Figure 1: recall error against items stored, one panel per key geometry."""
    figure, axes = _panels(geometries)
    for ax, geometry in zip(axes, geometries):
        for arm in ARMS:
            points = _points(summary, arm, geometry, dim)
            ax.plot([p["n"] for p in points], [max(1 - p["recall"], ERROR_FLOOR) for p in points], marker="o", ms=3, color=COLORS[arm], label=arm)
        ax.axhline(0.01, color="gray", ls=":", lw=1)
        ax.set_yscale("log")
        ax.set_ylim(ERROR_FLOOR / 2, 1.6)
        _log_axes(ax)
        ax.set_title("%s keys" % geometry)
        ax.set_xlabel("items stored (n)")
    axes[0].set_ylabel("recall error  1 - recall@1")
    axes[0].legend(frameon=False)
    figure.suptitle("Associative recall under load, d = %d   (lower is better; dotted line: 1%% error)" % dim, y=1.02)
    _save(figure, path)


def plot_capacity(summary: dict, dims: tuple, geometries: tuple, n_max: int, path: Path) -> None:
    """Figure 2: capacity N*99 against dimension, against the paper's 0.10-0.15 d claim."""
    figure, axes = _panels(geometries)
    for ax, geometry in zip(axes, geometries):
        for arm in ARMS:
            found = [(dim, summary["%s/%s/%d" % (arm, geometry, dim)]["n_star_99"]) for dim in dims]
            ax.plot([d for d, _ in found], [n if n is not None else n_max for _, n in found], "-", color=COLORS[arm], label=arm)
            solid = [(d, n) for d, n in found if n]
            hollow = [d for d, n in found if n is None]
            ax.plot([d for d, _ in solid], [n for _, n in solid], "o", color=COLORS[arm], ms=4)
            ax.plot(hollow, [n_max] * len(hollow), "^", mfc="none", color=COLORS[arm], ms=8)
        ax.plot(dims, [0.10 * d for d in dims], "--", color="gray", lw=1, label="0.10 d")
        ax.plot(dims, [0.15 * d for d in dims], ":", color="gray", lw=1.2, label="0.15 d")
        ax.set_yscale("log")
        _log_axes(ax)
        ax.set_title("%s keys" % geometry)
        ax.set_xlabel("dimension d")
    axes[0].set_ylabel("capacity  N*99  (items)")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    figure.suptitle("Largest load recalled with at least 99%% accuracy;  hollow triangle: at or above the largest n tested (%d)" % n_max, y=1.02)
    _save(figure, path)


def plot_fidelity(summary: dict, dim: int, geometries: tuple, path: Path) -> None:
    """Figure 3: cosine of the readout with the true value, with the n^-1/2 guide."""
    figure, axes = _panels(geometries)
    for ax, geometry in zip(axes, geometries):
        for arm in ARMS:
            points = _points(summary, arm, geometry, dim)
            ax.plot([p["n"] for p in points], [max(p["fidelity"], 1e-4) for p in points], marker="o", ms=3, color=COLORS[arm], label=arm)
        first = _points(summary, "hrr", geometry, dim)[0]
        span = [p["n"] for p in _points(summary, "hrr", geometry, dim)]
        ax.plot(span, [first["fidelity"] * (first["n"] / n) ** 0.5 for n in span], "--", color="gray", lw=1, label="slope -1/2")
        ax.set_yscale("log")
        _log_axes(ax)
        ax.set_title("%s keys" % geometry)
        ax.set_xlabel("items stored (n)")
    axes[0].set_ylabel("cos(readout, true value)")
    axes[0].legend(frameon=False, fontsize=8)
    figure.suptitle("Readout fidelity under load, d = %d" % dim, y=1.02)
    _save(figure, path)


def _decoder(dictionary_size) -> str:
    if dictionary_size:
        return "%d primitives; every stored value is one of them" % int(dictionary_size)
    return "the n stored values; every value is a candidate"


def _fmt_int(value) -> str:
    return "{:,}".format(int(value))


def _fmt_capacity(n_star, dim: int, n_max: int) -> str:
    if n_star is None:
        return ">=%s (off grid)" % _fmt_int(n_max)
    if n_star == 0:
        return "<16"
    return "%s  (%.3f d)" % (_fmt_int(n_star), n_star / dim)


def capacity_table(summary: dict, dims: tuple, geometries: tuple, n_max: int) -> list:
    lines = ["| Memory | Keys | " + " | ".join("d = %s" % _fmt_int(d) for d in dims) + " |", "|---|---|" + "---|" * len(dims)]
    for arm in ARMS:
        for geometry in geometries:
            cells = [_fmt_capacity(summary["%s/%s/%d" % (arm, geometry, dim)]["n_star_99"], dim, n_max) for dim in dims]
            lines.append("| %s | %s | %s |" % (arm, geometry, " | ".join(cells)))
    return lines


def fidelity_table(summary: dict, dim: int, geometries: tuple) -> list:
    lines = ["| Memory | " + " | ".join("%s slope" % geometry for geometry in geometries) + " |", "|---|" + "---|" * len(geometries)]
    for arm in ARMS:
        cells = []
        for geometry in geometries:
            slope = summary["%s/%s/%d" % (arm, geometry, dim)]["fidelity_slope"]
            cells.append("n/a" if slope is None else "%.2f" % slope)
        lines.append("| %s | %s |" % (arm, " | ".join(cells)))
    return lines


def diagnostics_table(diagnostics: dict, dims: tuple) -> list:
    lines = [
        "| d | Participation ratio, real | Participation ratio, whitened | Mean abs. cosine, real | Mean abs. cosine, whitened | Variance kept |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for dim in dims:
        entry = diagnostics.get(str(dim), {})
        lines.append(
            "| %s | %.1f | %.1f | %.3f | %.3f | %.0f%% |"
            % (
                _fmt_int(dim),
                entry.get("participation_ratio_real", float("nan")),
                entry.get("participation_ratio_whitened", float("nan")),
                entry.get("mean_abs_cosine_real", float("nan")),
                entry.get("mean_abs_cosine_whitened", float("nan")),
                100 * entry.get("variance_in_top_dim", float("nan")),
            )
        )
    return lines


def build(results_dir) -> Path:
    """Write figures and RESULTS.md into the run directory; return the path of RESULTS.md."""
    directory, summary, meta, config = load_run(results_dir)
    dims = tuple(sorted({int(point) for key in summary for point in [int(key.split("/")[-1])]}))
    geometries = tuple(geometry for geometry in GEOMETRIES if any(key.endswith("/" + geometry + "/" + str(dims[-1])) for key in summary))
    primary = dims[-1]
    n_max = max(point["n"] for key in summary for point in summary[key]["points"])
    figures = directory / "figures"
    figures.mkdir(exist_ok=True)
    plot_recall(summary, primary, geometries, figures / "recall_vs_n")
    plot_capacity(summary, dims, geometries, n_max, figures / "capacity_vs_d")
    plot_fidelity(summary, primary, geometries, figures / "fidelity_vs_n")

    elapsed = meta.get("elapsed_seconds")
    lines = [
        "# Results: holographic state capacity versus attention",
        "",
        "Generated by `python -I run.py report`. Every number below comes from `trials.csv` in this directory.",
        "",
        "## Setup",
        "",
        "| | |",
        "|---|---|",
        "| Embeddings | `%s` |" % meta.get("repo_id", config.get("repo_id")),
        "| Embedding width | %s |" % _fmt_int(meta.get("embedding_dim", 0)),
        "| Vocabulary | %s |" % _fmt_int(meta.get("vocab_size", 0)),
        "| Word-like items in the pool | %s |" % _fmt_int(meta.get("pool_size", 0)),
        "| Dimensions | %s |" % ", ".join(_fmt_int(d) for d in dims),
        "| Loads n | %s |" % ", ".join(_fmt_int(n) for n in meta.get("n_grid", [])),
        "| Trials | %s |" % _fmt_int(meta.get("trials", 0)),
        "| Seeds per condition | %s |" % config.get("seeds"),
        "| Queries per trial | up to %s |" % config.get("n_queries"),
        "| Decoder chooses among | %s |" % _decoder(config.get("dictionary_size", 0)),
        "| Wall time | %s min |" % ("%.1f" % (elapsed / 60) if elapsed is not None else "n/a"),
        "",
        "## Capacity",
        "",
        "Largest n whose mean recall@1 is at least 99%, with the ratio to d. `<16` means the smallest load already fails.",
        "",
        *capacity_table(summary, dims, geometries, n_max),
        "",
        "## Figures",
        "",
        "![Recall error against items stored](figures/recall_vs_n.svg)",
        "",
        "*Figure 1. Recall error against items stored at d = %s. Lower is better.*" % _fmt_int(primary),
        "",
        "![Capacity against dimension](figures/capacity_vs_d.svg)",
        "",
        "*Figure 2. Capacity N*99 against dimension. Dashed and dotted lines are 0.10 d and 0.15 d, the range claimed in the paper. A hollow triangle marks a memory that did not fail anywhere in the tested range.*",
        "",
        "![Readout fidelity against items stored](figures/fidelity_vs_n.svg)",
        "",
        "*Figure 3. Cosine of the readout with the true value at d = %s. The dashed guide has slope -1/2 on log-log axes.*" % _fmt_int(primary),
        "",
        "## Fidelity slope",
        "",
        "Slope of log fidelity against log n, below 1. A slope near -0.5 is the crosstalk law n^-1/2.",
        "",
        *fidelity_table(summary, primary, geometries),
        "",
        "## Embedding geometry",
        "",
        "Diagnostics of the pool vectors in each dimension. The participation ratio is bounded by d.",
        "",
        *diagnostics_table(meta.get("diagnostics", {}), dims),
        "",
    ]
    path = directory / "RESULTS.md"
    path.write_text("\n".join(lines) + "\n")
    return path

"""Associative recall under load: one trial, the pre-registered grid, and the summary."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from . import memories

ARMS = ("softmax", "linear", "hrr", "fhrr")
GEOMETRIES = ("real", "whitened", "random")
BETAS = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0, 2048.0)
TRIAL_FIELDS = (
    "arm", "geometry", "dim", "n", "seed", "queries",
    "recall", "margin", "fidelity", "beta", "readout_flops", "seconds",
)


@dataclass(frozen=True)
class Config:
    """Everything that determines a run, except the embedding table itself."""

    repo_id: str
    data_dir: Path
    out_dir: Path
    dims: tuple = (256, 512, 1024, 2048, 4096)
    geometries: tuple = GEOMETRIES
    arms: tuple = ARMS
    seeds: int = 20
    n_queries: int = 256
    betas: tuple = BETAS
    phase_scale: float = 0.6                # phase standard deviation (in units of pi) for unit vectors
    offset_seed: int = 20261221
    max_n: int = 1 << 30               # cap on the largest load (used by the smoke run)
    dictionary_size: int = 0           # 0: every stored value is a candidate; M: values come from M primitives

    def to_json(self) -> dict:
        data = asdict(self)
        for key in ("data_dir", "out_dir"):
            data[key] = str(data[key])
        return data


def stable_seed(*parts) -> int:
    """A 62-bit seed derived from the parts, so every random choice is reproducible."""
    digest = hashlib.blake2b("|".join(str(part) for part in parts).encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little") & ((1 << 62) - 1)


def n_grid(pool_size: int, max_n: int = 1 << 30, reserve: int = 0) -> tuple:
    """Powers of two from 16 up to the largest n for which 2n items and `reserve` more exist."""
    return tuple(n for n in (2**k for k in range(4, 18)) if 2 * n + reserve <= pool_size and n <= max_n)


def decode(readout: torch.Tensor, candidates: torch.Tensor, true_idx: torch.Tensor) -> tuple:
    """Nearest candidate by cosine. Returns (correct, margin, fidelity).

    margin is the cosine to the true value minus the best cosine to a wrong one;
    fidelity is the cosine to the true value alone.
    """
    sims = F.normalize(readout, dim=1) @ F.normalize(candidates, dim=1).T
    rows = torch.arange(readout.shape[0])
    fidelity = sims[rows, true_idx].clone()
    sims[rows, true_idx] = float("-inf")
    margin = fidelity - sims.max(dim=1).values
    return margin > 0, margin, fidelity


def run_trial(cfg: Config, views: dict, pool_size: int, n: int, dim: int, geometry: str, arm: str, seed: int, offset: torch.Tensor) -> dict:
    """Store n key-value pairs in one memory, query up to n_queries keys, decode.

    Without a dictionary, values are n further items and the decoder chooses among them.
    With a dictionary of M primitives, every value is one of the M and the decoder chooses
    among the M: the paper's setting, a Hopfield cleanup over 50 to 100 primitives.
    """
    started = time.perf_counter()
    size = cfg.dictionary_size
    positions = torch.randperm(pool_size, generator=torch.Generator().manual_seed(stable_seed(seed, "items")))
    key_pos = positions[size : size + n]
    value_pos = positions[size + n : size + 2 * n]
    if geometry == "random":
        vectors = F.normalize(
            torch.randn(size + 2 * n, dim, generator=torch.Generator().manual_seed(stable_seed(seed, "vectors", dim))),
            dim=1,
        )
        keys, values = vectors[size : size + n], vectors[size + n :]
        dictionary = vectors[:size]
    else:
        pool = views[(geometry, dim)]
        keys = pool[key_pos]
        dictionary = pool[positions[:size]] if size else None
        values = None if size else pool[value_pos]
    query_idx = torch.randperm(n, generator=torch.Generator().manual_seed(stable_seed(seed, "queries")))[: min(n, cfg.n_queries)]
    queries = keys[query_idx]
    if size:
        value_idx = torch.randint(0, size, (n,), generator=torch.Generator().manual_seed(stable_seed(seed, "values")))
        values, candidates, true_idx = dictionary[value_idx], dictionary, value_idx[query_idx]
    else:
        candidates, true_idx = values, query_idx

    def measure(readout: torch.Tensor, candidates: torch.Tensor, beta=None) -> dict:
        correct, margin, fidelity = decode(readout, candidates, true_idx)
        return {
            "recall": correct.float().mean().item(),
            "margin": margin.mean().item(),
            "fidelity": fidelity.mean().item(),
            "beta": beta,
        }

    if arm == "softmax":
        # Sweep the inverse temperature and keep the best run: the baseline gets every advantage.
        scores = queries @ keys.T
        best = None
        for beta in cfg.betas:
            result = measure(torch.softmax(beta * scores, dim=1) @ values, candidates, beta)
            rank = (result["recall"], result["margin"], -beta)
            if best is None or rank > best[0]:
                best = (rank, result)
        result = best[1]
    elif arm == "linear":
        result = measure(memories.linear_readout(keys, values, queries), candidates)
    elif arm == "hrr":
        result = measure(memories.hrr_readout(keys, values, queries), candidates)
    elif arm == "fhrr":
        scale = cfg.phase_scale * math.sqrt(dim)
        zkeys = memories.phase_encode(keys, offset, scale)
        zvalues = memories.phase_encode(values, offset, scale)
        zqueries = memories.phase_encode(queries, offset, scale)
        zcandidates = memories.phase_encode(candidates, offset, scale)
        result = measure(memories.fhrr_readout(zkeys, zvalues, zqueries), memories.to_real_space(zcandidates))
    else:
        raise ValueError("unknown memory: %s" % arm)

    row = {
        "arm": arm, "geometry": geometry, "dim": dim, "n": n, "seed": seed,
        "queries": int(query_idx.numel()), **result,
        "readout_flops": memories.readout_flops(arm, n, dim),
        "seconds": time.perf_counter() - started,
    }
    return {name: row.get(name) for name in TRIAL_FIELDS}


def run_grid(cfg: Config, pool_size: int, views: dict, embedding_dim: int, log=print) -> list:
    """Every trial of the grid. Items are drawn once per (n, seed) and shared by all memories."""
    ns = n_grid(pool_size, cfg.max_n, cfg.dictionary_size)
    dims = sorted({int(min(dim, embedding_dim)) for dim in cfg.dims})
    offsets = {dim: memories.random_phase_offset(dim, cfg.offset_seed) for dim in dims}
    total = len(dims) * len(ns) * cfg.seeds * len(cfg.geometries) * len(cfg.arms)
    rows, started, done = [], time.time(), 0
    for dim in dims:
        for n in ns:
            for seed in range(cfg.seeds):
                for geometry in cfg.geometries:
                    for arm in cfg.arms:
                        rows.append(run_trial(cfg, views, pool_size, n, dim, geometry, arm, seed, offsets[dim]))
                        done += 1
            elapsed = time.time() - started
            log(
                "d=%-5d n=%-6d %5.1f%%  %6.0f trials  %5.1f min elapsed  %5.1f min left"
                % (dim, n, 100 * done / total, done, elapsed / 60, elapsed / done * (total - done) / 60)
            )
    return rows


def _n_star(points: list, threshold: float):
    """Largest n whose mean recall reaches the threshold; 0 when none does, None when all do."""
    reached = [point["n"] for point in points if point["recall"] >= threshold]
    if not reached:
        return 0
    if len(reached) == len(points):
        return None
    return max(reached)


def _fidelity_slope(points: list):
    """Least-squares slope of log fidelity against log n (a guide, not a fit law)."""
    usable = [(math.log(p["n"]), math.log(p["fidelity"])) for p in points if 0 < p["fidelity"] < 1]
    if len(usable) < 3:
        return None
    mx = statistics.mean(x for x, _ in usable)
    my = statistics.mean(y for _, y in usable)
    denominator = sum((x - mx) ** 2 for x, _ in usable)
    return sum((x - mx) * (y - my) for x, y in usable) / denominator if denominator else None


def summarize(rows: list) -> dict:
    """Per (memory, geometry, dimension): recall by n with spread, capacity, and fidelity slope."""
    groups: dict = {}
    for row in rows:
        groups.setdefault("%s/%s/%d" % (row["arm"], row["geometry"], row["dim"]), {}).setdefault(row["n"], []).append(row)
    summary = {}
    for key, by_n in sorted(groups.items()):
        points = []
        for n in sorted(by_n):
            trials = by_n[n]
            recalls = [trial["recall"] for trial in trials]
            betas = [trial["beta"] for trial in trials if trial["beta"] is not None]
            points.append({
                "n": n,
                "trials": len(trials),
                "recall": statistics.mean(recalls),
                "recall_sd": statistics.stdev(recalls) if len(recalls) > 1 else 0.0,
                "margin": statistics.mean(trial["margin"] for trial in trials),
                "fidelity": statistics.mean(trial["fidelity"] for trial in trials),
                "beta": statistics.median(betas) if betas else None,
            })
        summary[key] = {
            "n_star_99": _n_star(points, 0.99),
            "n_star_90": _n_star(points, 0.90),
            "fidelity_slope": _fidelity_slope(points),
            "points": points,
        }
    return summary


def write_outputs(cfg: Config, rows: list, summary: dict, meta: dict) -> None:
    """trials.csv, summary.json and config.json in the run's output directory."""
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    with open(cfg.out_dir / "trials.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(TRIAL_FIELDS))
        writer.writeheader()
        writer.writerows(rows)
    (cfg.out_dir / "config.json").write_text(json.dumps(cfg.to_json(), indent=2))
    (cfg.out_dir / "summary.json").write_text(json.dumps({**meta, "summary": summary}, indent=2))

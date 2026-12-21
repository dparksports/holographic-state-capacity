#!/usr/bin/env python3
"""Fetch real token embeddings, run the capacity grid, render the report.

    python -I run.py all                     fetch (cached), run, report
    python -I run.py fetch                   download only the embedding tensor and tokenizer
    python -I run.py run --seeds 20          run the grid
    python -I run.py report                  rebuild figures and RESULTS.md from a run
    python -I run.py all --smoke             quick pipeline check, written to results/smoke

The interpreter's -I flag is supported: this file puts the repository root on sys.path itself.
"""

from __future__ import annotations

import argparse
import datetime
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from exp_capacity import embeddings, experiment  # noqa: E402

DEFAULT_MODEL = "mistralai/Mistral-7B-v0.1"


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("fetch", "run", "report", "all"))
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face repository of a causal language model (default: %(default)s)")
    parser.add_argument("--out", type=Path, help="results directory (default: results/<model name>)")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "embeddings", help="where tensors are cached")
    parser.add_argument("--dims", type=int, nargs="+", default=[256, 512, 1024, 2048, 4096], help="working dimensions (default: %(default)s)")
    parser.add_argument("--seeds", type=int, default=20, help="seeds per condition (default: %(default)s)")
    parser.add_argument("--n-queries", type=int, default=256, help="queries per trial, capped by n (default: %(default)s)")
    parser.add_argument("--geometries", nargs="+", choices=experiment.GEOMETRIES, default=list(experiment.GEOMETRIES))
    parser.add_argument("--arms", nargs="+", choices=experiment.ARMS, default=list(experiment.ARMS))
    parser.add_argument("--max-n", type=int, default=1 << 30, help="cap on the largest load")
    parser.add_argument("--dictionary", type=int, default=0, metavar="M", help="cleanup dictionary of M primitives: every value is one of them and the decoder chooses among them (default: 0, every stored value is a candidate)")
    parser.add_argument("--hf-token", default=os.environ.get("HF_TOKEN"), help="Hugging Face token for gated models (default: HF_TOKEN)")
    parser.add_argument("--smoke", action="store_true", help="tiny grid written to results/smoke, to check the pipeline")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    name = "smoke" if args.smoke else args.model.split("/")[-1].lower() + ("-dict%d" % args.dictionary if args.dictionary else "")
    out_dir = args.out or ROOT / "results" / name
    dims, seeds, n_queries, max_n = tuple(sorted(set(args.dims))), args.seeds, args.n_queries, args.max_n
    if args.smoke:
        dims, seeds, n_queries, max_n = (256, 512), 2, 32, 1024
    cfg = experiment.Config(
        repo_id=args.model, data_dir=args.data_dir, out_dir=out_dir, dims=dims,
        geometries=tuple(args.geometries), arms=tuple(args.arms), seeds=seeds, n_queries=n_queries, max_n=max_n,
        dictionary_size=args.dictionary,
    )

    if args.command in ("fetch", "run", "all"):
        started = time.time()
        table = embeddings.load_table(args.model, args.data_dir, args.hf_token)
        views, diagnostics = embeddings.project_views(table, dims)
        print(
            "embeddings %s: vocabulary %s x %d, %s word-like items, projected in %.0f s"
            % (args.model, format(table.matrix.shape[0], ","), table.matrix.shape[1], format(len(table.pool_tokens), ","), time.time() - started),
            file=sys.stderr,
        )

    if args.command in ("run", "all"):
        started = time.time()
        rows = experiment.run_grid(
            cfg, len(table.pool_tokens), views, table.matrix.shape[1],
            log=lambda line: print(line, file=sys.stderr, flush=True),
        )
        summary = experiment.summarize(rows)
        meta = {
            "repo_id": args.model,
            "captured_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "vocab_size": int(table.matrix.shape[0]),
            "embedding_dim": int(table.matrix.shape[1]),
            "pool_size": len(table.pool_tokens),
            "n_grid": list(experiment.n_grid(len(table.pool_tokens), max_n, args.dictionary)),
            "dims": sorted({row["dim"] for row in rows}),
            "trials": len(rows),
            "elapsed_seconds": time.time() - started,
            "diagnostics": diagnostics,
        }
        experiment.write_outputs(cfg, rows, summary, meta)
        print("%d trials in %.1f min -> %s" % (len(rows), meta["elapsed_seconds"] / 60, out_dir), file=sys.stderr)

    if args.command in ("report", "all"):
        from exp_capacity import report  # noqa: E402  (matplotlib is only needed here)

        print("wrote %s" % report.build(out_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())

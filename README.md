# holographic-state-capacity

How many key-value pairs can a fixed-size holographic state hold before recall fails,
measured against attention on the same inputs, with real language-model token embeddings.

This is the one experiment the review of the Holographic Language paper asked for. The
paper's Table 1 compared Participation Ratios of unequal-sized sets; this measures
capacity directly.

## Design in one paragraph

Store n key-value token pairs in one of four memories (softmax attention, linear
attention, real HRR, FHRR), query the keys, and decode each readout by nearest candidate.
Repeat across loads, dimensions and three key geometries (real embeddings, whitened
embeddings, random vectors). Every memory gets identical items, queries and decoder.
The predictions and the decision rule were fixed in [PREREGISTRATION.md](PREREGISTRATION.md)
before any real embedding was loaded.

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m pytest                       # 38 tests on synthetic vectors, offline
.venv/bin/python -I run.py all --smoke           # quick pipeline check
.venv/bin/python -I run.py all                   # fetch embeddings, run the grid, render
```

`fetch` downloads only the embedding tensor of the checkpoint (HTTP range requests, about
260 MB for Mistral-7B) into `data/embeddings/`, which is gitignored. Set `HF_TOKEN` and
pass `--model meta-llama/Meta-Llama-3-8B` to run the paper's own model if you have access.
`run.py` supports the interpreter's `-I` flag.

## Layout

| Path | Purpose |
|---|---|
| `PREREGISTRATION.md` | Design, predictions and decision rule, committed before the run |
| `exp_capacity/embeddings.py` | Fetch one tensor, pick word-like tokens, PCA and whitening |
| `exp_capacity/memories.py` | The four memories and the readout cost model |
| `exp_capacity/experiment.py` | The trial, the grid, capacity and fidelity summaries |
| `exp_capacity/report.py` | Figures and the generated results page |
| `tests/` | Synthetic-data tests of the mathematics and the mechanics |
| `results/<model>/` | `trials.csv`, `summary.json`, `figures/`, `RESULTS.md` |

## Results

See `results/mistral-7b-v0.1/RESULTS.md` once a run has been committed.

## Licence

Apache License 2.0. The FHRR arm follows `FHRRAlgebra` from
[Holographic-Language-for-AI](https://github.com/dparksports/Holographic-Language-for-AI).

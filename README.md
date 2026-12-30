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
.venv/bin/python -m pytest                       # 40 tests on synthetic vectors, offline
.venv/bin/python -I run.py all --smoke           # quick pipeline check
.venv/bin/python -I run.py all                   # fetch embeddings, run the grid, render
.venv/bin/python -I run.py all --dictionary 100  # the paper's decoder: cleanup over 100 primitives
```

`fetch` downloads only the embedding tensor of the checkpoint (HTTP range requests, about
260 MB for Mistral-7B) into `data/embeddings/`, which is gitignored. Set `HF_TOKEN` and
pass `--model meta-llama/Meta-Llama-3-8B` to run the paper's own model if you have access.
`run.py` supports the interpreter's `-I` flag.

## Layout

| Path | Purpose |
|---|---|
| `PREREGISTRATION.md` | Design, predictions and decision rule, committed before the run |
| `EXTENSION.md` | The dictionary runs, predicted and committed before they ran |
| `exp_capacity/embeddings.py` | Fetch one tensor, pick word-like tokens, PCA and whitening |
| `exp_capacity/memories.py` | The four memories and the readout cost model |
| `exp_capacity/experiment.py` | The trial, the grid, capacity and fidelity summaries |
| `exp_capacity/report.py` | Figures and the generated results page |
| `tests/` | Synthetic-data tests of the mathematics and the mechanics |
| `results/<model>/` | `trials.csv`, `summary.json`, `figures/`, `RESULTS.md` (`-dict100` and `-dict16` for the extension) |

## Results

Three runs, 20 and 21 December 2026, on an Apple-silicon Mac, on the 16,648 word-like tokens of
Mistral-7B-v0.1: the pre-registered grid of 12,000 trials in 11.6 minutes, then two dictionary
runs of 12,000 trials each in about 5 minutes. Every table and figure is in
[results/mistral-7b-v0.1/RESULTS.md](results/mistral-7b-v0.1/RESULTS.md). What follows reads them
against [PREREGISTRATION.md](PREREGISTRATION.md).

**Attention never missed.** Softmax attention recalled 100% at every load up to 8,192 items, in
every dimension and every key geometry. Linear attention held 1 to 4 d on real keys and 4 to 8 d
on whitened and random keys, off the top of the grid from d = 1,024. Predictions 2 and 6 hold.

Largest load recalled with at least 99% (N*99), items:

| Memory | d = 256 | d = 1,024 | d = 2,048 | d = 4,096 |
|---|---|---|---|---|
| softmax attention | 8,192 and above | 8,192 and above | 8,192 and above | 8,192 and above |
| linear attention, real keys | 256 | 4,096 | 8,192 and above | 8,192 and above |
| HRR, all three geometries | under 16 | 32 | 64 | 128 |
| FHRR, whitened or random keys | 16 | 64 | 128 | 128 |
| FHRR, real keys | 16 | 32 | 64 | 32 |

**The paper's claim.** The decision rule calls 0.10 to 0.15 d supported, 0.05 to 0.25 d partly
supported, and anything lower not supported. Here the decoder compares each readout with all n
stored values:

- HRR: 0.031 d at every dimension. Not supported.
- FHRR on whitened or random keys: 0.062 d up to d = 2,048 (partly supported). At d = 4,096 it
  is 0.031 d on the grid, and recall at 256 items is 97.1 to 97.6%, so the crossing sits just
  above 128.
- FHRR on real keys: 0.062 d at d = 256 and 512, falling to 0.008 d at d = 4,096. Not supported.

For this task and decoder the claim is two to four times too high.

**The paper's own decoder.** [EXTENSION.md](EXTENSION.md) was committed before two further runs
in which every value is one of M primitives and the decoder chooses among the M: M = 100, the
paper's cleanup, and M = 16. Capacity at 99% did not move. HRR holds 16 to 128 items and FHRR 16
to 128 at the same dimensions as before, with both dictionaries (`results/mistral-7b-v0.1-dict100`,
`results/mistral-7b-v0.1-dict16`). Recall between grid points does rise (HRR on random keys at
d = 4,096 and 256 items: 86% against all candidates, 91% with 100 primitives, 96% with 16), but
the next doubling still falls short of 99%. Predictions 7 and 8 were wrong, and the case they
named is what happened: a query fails once its readout is only about two standard deviations
above a wrong candidate, and at any load near capacity about 2% of queries are that weak, however
few the candidates. The limit is in the memory's readout, not in the decoder, and the claim does
not recover under the paper's own cleanup. Two side observations: with M = 100 a load of 16 items
gets harder, because the decoder then compares against 99 wrong primitives instead of 15; and
linear attention loses capacity when values repeat, since keys sharing a value pool their leakage
onto it (at d = 256, from 8,192 items and more to 512 with 100 primitives and 128 with 16).

**Why the bundles stop there.** HRR's recall follows a single quantity, m = √(d/n): the mean
fidelity in units of one wrong candidate's standard deviation. 99% needs m between 4 and 5.6,
which fixes N*99 at d/16 to d/32 (measured: d/32). Prediction 3 expected two to four times more
because it used the average fidelity. A query's fidelity in fact scatters from query to query
with relative width √(n/d) (measured on random vectors: 0.184, 0.252, 0.350, against 0.176, 0.250,
0.353 predicted), so in those units a query's margin is Normal with mean √(d/n) and standard
deviation 1, and the 99% line is set by the least lucky few percent of queries. Fidelity itself
falls as 1/√(n+1), slope -0.49 to -0.51 at every dimension, as prediction 5 said.

FHRR has the same mechanism with less scatter, and reaches 99% at m of about 4, hence d/16. Above
about 150 items a second effect joins in: its cosine to the true value levels off at 0.03, the
residual agreement the phase encoding was tuned to, and stops tracking recall (0.053 when recall
is 57%). A superposition grows that common part linearly in n and the item-specific part as √n,
so past a few hundred items the common part wins whatever d is. Capacity stops doubling between
d = 2,048 and 4,096, and the fidelity slope is -0.35, so prediction 5 holds for HRR and not for
FHRR.

**Real embeddings.** Whitening changed nothing for HRR: real, whitened and random keys give the
same capacity and near-identical recall at every load, because word tokens are already close to
orthogonal (mean absolute cosine 0.018 at d = 4,096, against 0.011 for random vectors). For FHRR
the phase encoding is the problem: real keys keep a quarter of random capacity at d = 4,096 and
recall 91% at 64 items, while whitened keys match random keys at every load. So real embeddings
can be bound without preprocessing by HRR, and not by this FHRR encoding. Prediction 4 was right
about FHRR and wrong about HRR.

**Prediction 1** holds except at d = 256, where HRR recalls 96 to 98% at 16 items.

By the line drawn in the pre-registration, HRR on whitened embeddings is under 0.05 d, so a
fixed-size state at this capacity is a small cache in front of attention rather than a
replacement for it. FHRR sits on that line.

## Licence

Apache License 2.0. The FHRR arm follows `FHRRAlgebra` from
[Holographic-Language-for-AI](https://github.com/dparksports/Holographic-Language-for-AI).

---

Copyright © 2026 Dan Park.
Released under the [Apache License 2.0](LICENSE).
Made with ❤️ in California.

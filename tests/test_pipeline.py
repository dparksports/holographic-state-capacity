"""Trial mechanics, summary rules, and the offline parts of the embedding loader."""

import json

import pytest
import torch

from exp_capacity import embeddings, experiment, memories
from exp_capacity.experiment import TRIAL_FIELDS, Config, _n_star, n_grid, run_trial, stable_seed, summarize


def test_n_grid_is_powers_of_two_bounded_by_the_pool():
    assert n_grid(1000) == (16, 32, 64, 128, 256)
    assert n_grid(1000, 50) == (16, 32)
    assert n_grid(20) == ()


def test_n_grid_reserves_items_for_a_dictionary():
    assert n_grid(1000, reserve=100) == (16, 32, 64, 128, 256)
    assert n_grid(1000, reserve=900) == (16, 32)      # keys and the dictionary have to fit alongside 2n


def test_dictionary_mode_decodes_against_the_primitives_and_never_lowers_capacity():
    """With M primitives the decoder chooses among the M: attention stays perfect and bundles can only gain."""
    def n_star(dictionary):
        cfg = Config(repo_id="test", data_dir=".", out_dir=".", dims=(1024,), seeds=2, n_queries=64, max_n=256, dictionary_size=dictionary)
        rows = [run_trial(cfg, {}, 4096, n, 1024, "random", arm, seed, _offset(1024)) for n in (16, 64, 256) for arm in ("softmax", "hrr") for seed in range(2)]
        return summarize(rows)

    plain, small = n_star(0), n_star(8)
    assert small["softmax/random/1024"]["n_star_99"] is None
    assert small["hrr/random/1024"]["n_star_99"] >= plain["hrr/random/1024"]["n_star_99"]


def test_n_star_takes_the_largest_passing_load():
    points = [{"n": 16, "recall": 1.0}, {"n": 32, "recall": 0.995}, {"n": 64, "recall": 0.95}, {"n": 128, "recall": 0.5}]
    assert _n_star(points, 0.99) == 32
    assert _n_star(points, 0.90) == 64
    assert _n_star(points[:2], 0.99) is None      # every load passes: capacity is off the grid
    assert _n_star(points[3:], 0.99) == 0         # the smallest load already fails


def test_stable_seed_is_reproducible_and_separates_inputs():
    assert stable_seed(1, "items") == stable_seed(1, "items")
    assert stable_seed(1, "items") != stable_seed(2, "items")
    assert stable_seed(1, "items") != stable_seed(1, "queries")


def _offset(dim):
    return memories.random_phase_offset(dim, experiment.Config.__dataclass_fields__["offset_seed"].default)


def test_trial_runs_every_memory_and_summarises(tmp_path):
    cfg = Config(repo_id="test", data_dir=tmp_path, out_dir=tmp_path, dims=(256,), seeds=2, n_queries=32, max_n=256)
    rows = [
        run_trial(cfg, {}, 2048, n, 256, "random", arm, seed, _offset(256))
        for n in (16, 256)
        for arm in experiment.ARMS
        for seed in range(2)
    ]
    assert len(rows) == 16
    assert all(set(row) == set(TRIAL_FIELDS) for row in rows)
    summary = summarize(rows)
    assert summary["softmax/random/256"]["n_star_99"] is None
    # Capacity is about d / (2 ln n) items: 256 items at d = 256 is far past it, 16 is borderline.
    for arm in ("hrr", "fhrr"):
        assert summary["%s/random/256" % arm]["n_star_99"] in (0, 16)
        assert summary["%s/random/256" % arm]["n_star_90"] == 16
    assert summary["softmax/random/256"]["points"][0]["beta"] is not None


def test_trials_share_items_across_memories_for_the_same_load_and_seed():
    cfg = Config(repo_id="test", data_dir=".", out_dir=".", dims=(512,), seeds=1, n_queries=64, max_n=64)
    soft = run_trial(cfg, {}, 4096, 64, 512, "random", "softmax", 3, _offset(512))
    linear = run_trial(cfg, {}, 4096, 64, 512, "random", "linear", 3, _offset(512))
    assert soft["recall"] == linear["recall"] == 1.0


@pytest.mark.parametrize("arm", experiment.ARMS)
def test_sanity_floor_at_the_smallest_load_on_random_keys(arm):
    cfg = Config(repo_id="test", data_dir=".", out_dir=".", dims=(1024,), seeds=1, n_queries=256, max_n=16)
    row = run_trial(cfg, {}, 4096, 16, 1024, "random", arm, 0, _offset(1024))
    assert row["recall"] >= 0.99


def test_unknown_memory_is_rejected():
    cfg = Config(repo_id="test", data_dir=".", out_dir=".", dims=(64,), seeds=1, n_queries=8, max_n=16)
    with pytest.raises(ValueError):
        run_trial(cfg, {}, 64, 16, 64, "random", "attention", 0, _offset(64))


# ---------------------------------------------------------------- embeddings, offline parts

def test_parse_header_locates_the_tensor_bytes():
    header = json.dumps({"model.embed_tokens.weight": {"dtype": "BF16", "shape": [3, 4], "data_offsets": [8, 32]}}).encode()
    entry = embeddings.parse_header(len(header).to_bytes(8, "little"), header, "fake.safetensors")
    assert entry["dtype"] == "BF16" and entry["shape"] == [3, 4]
    assert entry["data_begin"] == 8 + len(header) + 8
    assert entry["data_end"] == 8 + len(header) + 32


def test_parse_header_rejects_a_checkpoint_without_the_tensor():
    header = json.dumps({"other": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
    with pytest.raises(RuntimeError):
        embeddings.parse_header(len(header).to_bytes(8, "little"), header, "fake")


@pytest.mark.parametrize("dtype", ["BF16", "F16", "F32"])
def test_decode_tensor_restores_the_values(dtype):
    values = torch.tensor([[1.0, -2.5], [0.5, 4096.0]])
    if dtype == "BF16":
        raw = (values.view(torch.int32) >> 16).to(torch.uint16).numpy().tobytes()
    elif dtype == "F16":
        raw = values.to(torch.float16).numpy().tobytes()
    else:
        raw = values.numpy().tobytes()
    decoded = embeddings.decode_tensor(raw, {"dtype": dtype, "shape": [2, 2]})
    assert torch.equal(decoded, values)


def test_token_pool_keeps_lowercase_words_of_three_letters_and_drops_space_markers():
    vocab = {"<unk>": 0, "▁": 1, "Ġcat": 3, "▁running": 4, "▁the": 5, "Hello": 7, "ab": 9, "▁x": 11, "▁don": 12}
    ids, words = embeddings.token_pool(vocab)
    assert ids == [3, 4, 5, 12] and words == ["cat", "running", "the", "don"]


def test_token_pool_without_a_vocabulary_is_empty():
    assert embeddings.token_pool(None) == ([], [])
    assert embeddings.token_pool({}) == ([], [])


def test_first_unique_rows_keeps_the_first_of_each_distinct_vector():
    rows = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    assert embeddings.first_unique_rows(rows) == [0, 1, 4]


def _synthetic_table():
    """2000 tokens in 32 dimensions whose variance is concentrated in the first four."""
    generator = torch.Generator().manual_seed(0)
    scale = torch.cat((torch.full((4,), 8.0), torch.ones(28)))
    matrix = torch.randn(2000, 32, generator=generator) * scale
    ids = torch.arange(2000)
    return embeddings.EmbeddingTable("synthetic/model", matrix, ids, tuple("t%d" % i for i in range(2000)))


@pytest.mark.parametrize("dim", [8, 32])
def test_project_views_returns_unit_vectors_and_whitening_removes_anisotropy(dim):
    views, diagnostics = embeddings.project_views(_synthetic_table(), (dim,))
    real, whitened = views[("real", dim)], views[("whitened", dim)]
    assert real.shape == whitened.shape == (2000, dim)
    assert torch.allclose(real.norm(dim=1), torch.ones(2000), atol=1e-4)
    assert torch.allclose(whitened.norm(dim=1), torch.ones(2000), atol=1e-4)
    assert diagnostics[str(dim)]["participation_ratio_whitened"] > 0.9 * dim
    assert diagnostics[str(dim)]["participation_ratio_real"] < diagnostics[str(dim)]["participation_ratio_whitened"]


def test_project_views_keeps_the_variance_share_honest():
    _, diagnostics = embeddings.project_views(_synthetic_table(), (4, 32))
    assert 0.9 < diagnostics["4"]["variance_in_top_dim"] < 1.0
    assert diagnostics["32"]["variance_in_top_dim"] == pytest.approx(1.0, abs=1e-5)

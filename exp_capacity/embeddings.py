"""Real token embeddings: fetch one tensor, pick word-like tokens, project to working dimensions.

Only the embedding matrix of a checkpoint is needed. It is fetched with HTTP range
requests, so a multi-gigabyte checkpoint costs a few hundred megabytes of download.
Nothing from the checkpoint is executed; the bytes are parsed as plain arrays.

The token pool follows the polysemy experiment in Holographic-Language-for-AI:
pure-alphabetic, lowercase tokens of at least three letters.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch

HF_BASE = "https://huggingface.co"
EMBED_TENSOR = "model.embed_tokens.weight"
INDEX_FILE = "model.safetensors.index.json"
SINGLE_FILE = "model.safetensors"
TOKENIZER_FILE = "tokenizer.json"
USER_AGENT = "holographic-state-capacity/0.1"
MAX_HEADER_BYTES = 64 << 20
MAX_TENSOR_BYTES = 8 << 30

_WORD = re.compile(r"[a-z]{3,}")
_ITEM_SIZE = {"BF16": 2, "F16": 2, "F32": 4}


@dataclass(frozen=True)
class EmbeddingTable:
    """An embedding matrix plus the word-like tokens that may serve as items."""

    repo_id: str
    matrix: torch.Tensor      # (vocab, d0), float32
    pool_ids: torch.Tensor    # (P,) long
    pool_tokens: tuple        # (P,) str, parallel to pool_ids


def _get(
    url: str,
    byte_range: Optional[tuple] = None,
    token: Optional[str] = None,
    max_bytes: int = MAX_HEADER_BYTES,
) -> bytes:
    """GET a URL, or one byte range of it. Refuses a body larger than max_bytes."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    if byte_range is not None:
        request.add_header("Range", "bytes=%d-%d" % byte_range)
    if token:
        request.add_header("Authorization", "Bearer " + token)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                if byte_range is not None and response.status != 206:
                    raise RuntimeError("server ignored the byte range: " + url)
                length = int(response.headers.get("Content-Length") or 0)
                if length > max_bytes:
                    raise RuntimeError(
                        "response of %d bytes exceeds the %d byte limit: %s" % (length, max_bytes, url)
                    )
                data = response.read(max_bytes + 1)
                if len(data) > max_bytes:
                    raise RuntimeError("response exceeded the %d byte limit: %s" % (max_bytes, url))
                return data
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == 3:
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def shard_url_for(repo_id: str, token: Optional[str] = None) -> str:
    """URL of the checkpoint file that holds the embedding tensor."""
    try:
        index = json.loads(_get("%s/%s/resolve/main/%s" % (HF_BASE, repo_id, INDEX_FILE), token=token))
        shard = index.get("weight_map", {}).get(EMBED_TENSOR)
        if shard is None:
            raise RuntimeError("%s is not listed in %s of %s" % (EMBED_TENSOR, INDEX_FILE, repo_id))
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            raise
        shard = SINGLE_FILE
    return "%s/%s/resolve/main/%s" % (HF_BASE, repo_id, shard)


def tensor_header(url: str, token: Optional[str] = None) -> dict:
    """Read the safetensors header of a remote file; return the embedding tensor's entry."""
    raw_length = _get(url, (0, 7), token)
    header_length = int.from_bytes(raw_length, "little")
    if not 0 < header_length <= MAX_HEADER_BYTES:
        raise RuntimeError("implausible safetensors header length %d" % header_length)
    return parse_header(raw_length, _get(url, (8, 8 + header_length - 1), token), url)


def parse_header(raw_length: bytes, header_bytes: bytes, source: str = "shard") -> dict:
    """Interpret a safetensors header: the embedding tensor's entry with absolute byte offsets."""
    header_length = int.from_bytes(raw_length, "little")
    header = json.loads(header_bytes.decode("utf-8"))
    if EMBED_TENSOR not in header:
        raise RuntimeError("%s has no tensor named %s" % (source, EMBED_TENSOR))
    entry = dict(header[EMBED_TENSOR])
    entry["source"] = source
    entry["data_begin"] = 8 + header_length + entry["data_offsets"][0]
    entry["data_end"] = 8 + header_length + entry["data_offsets"][1]
    return entry


def fetch_embedding(repo_id: str, data_dir, token: Optional[str] = None) -> tuple:
    """Download the embedding tensor into data_dir (cached); return (path, header entry)."""
    out_dir = Path(data_dir) / repo_id.replace("/", "__")
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path, meta_path = out_dir / "embed_tokens.bin", out_dir / "embed_tokens.json"
    if raw_path.exists() and meta_path.exists():
        return raw_path, json.loads(meta_path.read_text())
    url = shard_url_for(repo_id, token)
    entry = tensor_header(url, token)
    raw = _get(url, (entry["data_begin"], entry["data_end"] - 1), token, MAX_TENSOR_BYTES)
    if len(raw) != entry["data_end"] - entry["data_begin"]:
        raise RuntimeError("short download for %s: %d of %d bytes" % (repo_id, len(raw), entry["data_end"] - entry["data_begin"]))
    tmp = raw_path.with_suffix(".part")
    tmp.write_bytes(raw)
    tmp.replace(raw_path)
    meta_path.write_text(json.dumps(entry, indent=2))
    return raw_path, entry


def fetch_tokenizer_vocab(repo_id: str, data_dir, token: Optional[str] = None) -> Optional[dict]:
    """Return the tokenizer's token -> id mapping, or None when it is unavailable."""
    path = Path(data_dir) / repo_id.replace("/", "__") / TOKENIZER_FILE
    if not path.exists():
        try:
            path.write_bytes(_get("%s/%s/resolve/main/%s" % (HF_BASE, repo_id, TOKENIZER_FILE), token=token))
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            raise
    vocab = json.loads(path.read_text(encoding="utf-8")).get("model", {}).get("vocab")
    return vocab if isinstance(vocab, dict) else None


def token_pool(vocab: Optional[dict]) -> tuple:
    """Word-like tokens: drop the leading space marker; keep pure lowercase words of 3+ letters."""
    if not vocab:
        return [], []
    ids, words = [], []
    for token, token_id in vocab.items():
        word = token[1:] if token[:1] in ("▁", "Ġ", " ") else token
        if _WORD.fullmatch(word):
            ids.append(int(token_id))
            words.append(word)
    order = sorted(range(len(ids)), key=lambda i: ids[i])
    return [ids[i] for i in order], [words[i] for i in order]


def decode_tensor(raw: bytes, entry: dict) -> torch.Tensor:
    """Parse raw safetensors bytes of one tensor into a float32 matrix."""
    shape = tuple(int(s) for s in entry["shape"])
    dtype = entry["dtype"]
    if dtype not in _ITEM_SIZE:
        raise ValueError("unsupported dtype %s" % dtype)
    buffer = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
    if dtype == "BF16":
        flat = (buffer.view(torch.uint16).to(torch.int32) << 16).view(torch.float32)
    elif dtype == "F16":
        flat = buffer.view(torch.float16).to(torch.float32)
    else:
        flat = buffer.view(torch.float32)
    return flat.reshape(shape)


def load_table(repo_id: str, data_dir, token: Optional[str] = None) -> EmbeddingTable:
    """Load the embedding matrix and the word-like token pool, without duplicate vectors."""
    raw_path, entry = fetch_embedding(repo_id, data_dir, token)
    matrix = decode_tensor(raw_path.read_bytes(), entry)
    ids, words = token_pool(fetch_tokenizer_vocab(repo_id, data_dir, token))
    if not ids:
        # No tokenizer vocabulary available: every id past the reserved region is an item.
        ids = list(range(min(32, matrix.shape[0]), matrix.shape[0]))
        words = ["<id %d>" % i for i in ids]
    keep = first_unique_rows(matrix[ids])
    pool_ids = torch.tensor([ids[i] for i in keep], dtype=torch.long)
    pool_tokens = tuple(words[i] for i in keep)
    return EmbeddingTable(repo_id, matrix.contiguous(), pool_ids, pool_tokens)


def first_unique_rows(rows: torch.Tensor) -> list:
    """Indices of the first occurrence of each distinct row (duplicate embeddings are not items)."""
    seen: dict = {}
    for row, unique_id in enumerate(torch.unique(rows, dim=0, return_inverse=True)[1].tolist()):
        seen.setdefault(unique_id, row)
    return sorted(seen.values())


def _participation_ratio(x: torch.Tensor) -> float:
    """(sum of eigenvalues)^2 / sum of squared eigenvalues of the covariance of x."""
    centred = x - x.mean(0, keepdim=True)
    eigenvalues = torch.linalg.eigvalsh(centred.T @ centred).clamp_min(0)
    return (eigenvalues.sum() ** 2 / (eigenvalues**2).sum()).item()


def _mean_abs_cosine(x: torch.Tensor, pairs: int = 4096, seed: int = 0) -> float:
    """Mean absolute cosine between random pairs of rows."""
    generator = torch.Generator().manual_seed(seed)
    left = torch.randint(0, x.shape[0], (pairs,), generator=generator)
    right = torch.randint(0, x.shape[0], (pairs,), generator=generator)
    unit = torch.nn.functional.normalize(x, dim=1)
    return (unit[left] * unit[right]).sum(1).abs().mean().item()


def project_views(table: EmbeddingTable, dims) -> tuple:
    """Project the pool tokens onto the top principal components.

    Returns views, diagnostics. views[(geometry, d)] holds unit vectors (P, d) for
    geometry "real" (PCA scores, anisotropy kept) and "whitened" (each component scaled
    to unit variance before rows are normalised).
    """
    items = table.matrix[table.pool_ids.to(table.matrix.device)]
    centred = items - items.mean(0, keepdim=True)
    covariance = centred.T @ centred / (centred.shape[0] - 1)
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    eigenvalues = eigenvalues.flip(0).clamp_min(0)
    eigenvectors = eigenvectors.flip(1)

    views, diagnostics = {}, {}
    for dim in dims:
        dim = int(min(dim, items.shape[1]))
        scale = eigenvalues[:dim].clamp_min(1e-12).sqrt()
        real = torch.nn.functional.normalize(centred @ eigenvectors[:, :dim], dim=1)
        whitened = torch.nn.functional.normalize((centred @ eigenvectors[:, :dim]) / scale, dim=1)
        views[("real", dim)], views[("whitened", dim)] = real, whitened
        diagnostics[str(dim)] = {
            "participation_ratio_real": _participation_ratio(real),
            "participation_ratio_whitened": _participation_ratio(whitened),
            "mean_abs_cosine_real": _mean_abs_cosine(real),
            "mean_abs_cosine_whitened": _mean_abs_cosine(whitened),
            "variance_in_top_dim": eigenvalues[:dim].sum().item() / eigenvalues.sum().item(),
        }
    return views, diagnostics

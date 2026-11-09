#!/usr/bin/env python3
"""Extract the FineWeb .bin files: FineWeb-Edu documents embedded with EmbeddingGemma.

The paper's FineWeb dataset (Table 1) is FineWeb-Edu (HuggingFaceFW/fineweb-edu)
embedded with EmbeddingGemma (google/embeddinggemma-300m): 768-d float32 vectors.
This script produces the two files the walkthrough starts from (README, "0. Data"):

  80M_float.bin  the first 80M documents of FineWeb-Edu sample-100BT, in file
                 order (parquet files sorted by name, rows in file order)
  80M_query.bin  10,000 documents sampled at random (fixed seed) from the rest of
                 sample-100BT, so no query is also a data vector

Both use the .bin layout [uint32 n][uint32 dim][n x dim float32, row-major].
Row i of 80M_float.bin is document i, so the walkthrough's base set is
documents [0, 50M) and the insert stream continues from row 50M. The FineWeb
document ids of the rows are written next to each file (80M_float_ids.txt,
80M_query_ids.txt).

Documents are encoded as EmbeddingGemma's sentence-transformers configuration
encodes documents: the "document" prompt ("title: none | text: "), at most
2048 tokens, mean pooling, two dense projections, and L2 normalization. Queries
are documents too and use the same prompt (--query-prompt-name changes it).
The model runs in bfloat16 (--dtype; it does not support float16), and the
embeddings are re-normalized in float32.

The work is split into chunks (one per parquet file, or --chunk-rows rows),
each embedded on one GPU and stored under <work-dir>/emb. Every step is
idempotent, so an interrupted run resumes where it stopped:

  plan      list the parquet files, fix the data and query rows and the chunks,
            and download the model -> <work-dir>/manifest.json
  download  (optional) prefetch the parquet files; embed fetches what it reads
  embed     embed chunks; each worker (one per GPU with --parallel, on any
            number of nodes) claims chunks that are neither done nor claimed
  status    show which chunks are done
  merge     concatenate the chunks into the .bin files and verify them

scripts/fineweb_extract.sh runs all steps, on Slurm or on local GPUs.

Requirements: Python 3.10+, torch with CUDA, transformers>=4.56,
sentence-transformers>=5.1, pyarrow, huggingface_hub, numpy. Tested with torch
2.8.0+cu128, transformers 4.57.1, sentence-transformers 5.1.2. EmbeddingGemma
is a gated model: accept its license on Hugging Face and log in
(`hf auth login`, or set HF_TOKEN).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import socket
import struct
import sys
import time
from pathlib import Path

import numpy as np

DATASET = "HuggingFaceFW/fineweb-edu"
SUBSET = "sample/100BT"
MODEL = "google/embeddinggemma-300m"
COLUMNS = ["text", "id"]


WORKER = os.environ.get("FINEWEB_WORKER")


def log(msg: str) -> None:
    tag = f" [{WORKER}]" if WORKER else ""
    print(f"[{time.strftime('%H:%M:%S')}]{tag} {msg}", flush=True)


def write_atomic(path: Path, data: bytes | str) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data.encode() if isinstance(data, str) else data)
    os.replace(tmp, path)


def runs(keys: np.ndarray):
    """(key, begin, end) for each run of equal values in a sorted array."""
    cut = np.flatnonzero(np.diff(keys)) + 1
    bounds = np.concatenate(([0], cut, [len(keys)]))
    for b, e in zip(bounds[:-1], bounds[1:]):
        yield int(keys[b]), int(b), int(e)


def parse_chunks(spec: str, n: int) -> list[int]:
    """'all', '7', '0-9,12', 'query' -> chunk indices (the query chunk is last)."""
    if spec == "all":
        return list(range(n))
    out = []
    for part in spec.split(","):
        if part == "query":
            out.append(n - 1)
        elif "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    if any(not 0 <= i < n for i in out):
        raise SystemExit(f"chunk spec {spec!r} is outside 0..{n - 1}")
    return out


def format_ranges(idx: list[int]) -> str:
    """[0, 1, 2, 5] -> '0-2,5' (Slurm --array syntax)."""
    parts, i = [], 0
    while i < len(idx):
        j = i
        while j + 1 < len(idx) and idx[j + 1] == idx[j] + 1:
            j += 1
        parts.append(str(idx[i]) if i == j else f"{idx[i]}-{idx[j]}")
        i = j + 1
    return ",".join(parts)


# --------------------------------------------------------------------------
# Work directory
# --------------------------------------------------------------------------

class Work:
    """<work-dir>: manifest.json, raw/ (parquet), model/ (EmbeddingGemma), emb/ (chunks)."""

    def __init__(self, root: str):
        self.root = Path(root)
        self.manifest_path = self.root / "manifest.json"
        self.raw = self.root / "raw"
        self.model = self.root / "model"
        self.emb = self.root / "emb"
        self._m = None

    @property
    def m(self) -> dict:
        if self._m is None:
            if not self.manifest_path.exists():
                raise SystemExit(f"{self.manifest_path} not found; run `plan` first")
            self._m = json.loads(self.manifest_path.read_text())
        return self._m

    def file_path(self, fi: int) -> Path:
        return self.raw / self.m["files"][fi]["path"]

    def file_ok(self, fi: int) -> bool:
        p = self.file_path(fi)
        return p.exists() and p.stat().st_size == self.m["files"][fi]["size"]

    def chunk_rows(self, ci: int) -> np.ndarray:
        """Global row numbers of chunk ci, sorted."""
        c = self.m["chunks"][ci]
        if "rows" in c:
            return np.asarray(c["rows"], dtype=np.int64)
        return np.arange(c["start"], c["start"] + c["count"], dtype=np.int64)

    def file_index(self, rows: np.ndarray) -> np.ndarray:
        starts = np.array([f["start"] for f in self.m["files"]], dtype=np.int64)
        return np.searchsorted(starts, rows, side="right") - 1

    def chunk_files(self, ci: int) -> list[int]:
        return sorted({int(f) for f in np.unique(self.file_index(self.chunk_rows(ci)))})

    def out(self, ci: int, ext: str) -> Path:
        return self.emb / f"{self.m['chunks'][ci]['name']}.{ext}"

    def chunk_info(self, ci: int) -> dict | None:
        """The chunk's metadata if it is complete and belongs to this plan."""
        try:
            info = json.loads(self.out(ci, "json").read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return None
        if info.get("plan_id") != self.m["plan_id"]:
            return None
        if not (self.out(ci, "npy").exists() and self.out(ci, "ids").exists()):
            return None
        return info


# --------------------------------------------------------------------------
# plan
# --------------------------------------------------------------------------

def cmd_plan(args) -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, HfFileSystem, snapshot_download
    from huggingface_hub.hf_api import RepoFile

    work = Work(args.work_dir)
    config = {k: getattr(args, k) for k in (
        "dataset", "dataset_revision", "subset", "max_files", "num_data", "num_queries",
        "query_seed", "chunk_rows", "model", "model_revision", "prompt_name",
        "query_prompt_name", "max_seq_length", "dtype")}
    if work.manifest_path.exists():
        old = work.m["config"]
        diff = {k: (old.get(k), v) for k, v in config.items() if old.get(k) != v}
        if diff:
            raise SystemExit(f"{work.manifest_path} was planned with other settings "
                             f"(planned, requested): {diff}\nuse another --work-dir, "
                             f"or delete it to start over")
        log(f"plan exists: {work.manifest_path} ({len(work.m['chunks'])} chunks)")
        return

    api = HfApi()
    ds_rev = api.dataset_info(args.dataset, revision=args.dataset_revision).sha
    entries = sorted((e for e in api.list_repo_tree(args.dataset, path_in_repo=args.subset,
                                                    repo_type="dataset", revision=ds_rev)
                      if isinstance(e, RepoFile) and e.path.endswith(".parquet")),
                     key=lambda e: e.path)
    if args.max_files:
        entries = entries[:args.max_files]
    if not entries:
        raise SystemExit(f"no parquet files under {args.dataset}/{args.subset}")
    log(f"{args.dataset}@{ds_rev[:10]} {args.subset}: {len(entries)} parquet files, "
        f"{sum(e.size for e in entries) / 1e9:.1f} GB; reading row counts")

    fs = HfFileSystem()

    def num_rows(e) -> int:
        local = work.raw / e.path
        if local.exists() and local.stat().st_size == e.size:
            return pq.ParquetFile(local).metadata.num_rows
        with fs.open(f"datasets/{args.dataset}@{ds_rev}/{e.path}", "rb", block_size=1 << 20) as f:
            return pq.ParquetFile(f).metadata.num_rows

    with concurrent.futures.ThreadPoolExecutor(16) as ex:
        rows = list(ex.map(num_rows, entries))
    starts = np.concatenate(([0], np.cumsum(rows)))
    total = int(starts[-1])
    if total < args.num_data + args.num_queries:
        raise SystemExit(f"{total} documents < {args.num_data} data + {args.num_queries} queries")
    files = [{"path": e.path, "size": e.size, "rows": r, "start": int(s)}
             for e, r, s in zip(entries, rows, starts)]

    # Data: documents [0, num_data), one chunk per file (or per chunk_rows).
    chunks = []
    for f in files:
        lo, hi = f["start"], min(f["start"] + f["rows"], args.num_data)
        step = args.chunk_rows or max(hi - lo, 1)
        for a in range(lo, hi, step):
            chunks.append({"name": f"data_{len(chunks):04d}", "kind": "data",
                           "start": a, "count": min(a + step, hi) - a})
    # Queries: a seeded uniform sample of the documents after the data, in row order.
    rng = np.random.default_rng(args.query_seed)
    q = np.sort(rng.choice(total - args.num_data, size=args.num_queries, replace=False)
                + args.num_data)
    chunks.append({"name": "query", "kind": "query", "count": len(q), "rows": q.tolist()})

    log(f"model {args.model}: downloading to {work.model}")
    model_rev = api.model_info(args.model, revision=args.model_revision).sha
    snapshot_download(args.model, revision=model_rev, local_dir=work.model,
                      ignore_patterns=["*.ipynb"])
    st_cfg = json.loads((work.model / "config_sentence_transformers.json").read_text())
    prompts = st_cfg.get("prompts", {})
    for name in (args.prompt_name, args.query_prompt_name):
        if name not in prompts:
            raise SystemExit(f"prompt {name!r} not in the model's prompts {sorted(prompts)}")

    m = {
        "config": config,
        "dataset_revision": ds_rev,
        "model_revision": model_rev,
        "prompts": {"data": prompts[args.prompt_name], "query": prompts[args.query_prompt_name]},
        "total_rows": total,
        "files": files,
        "chunks": chunks,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    m["plan_id"] = hashlib.sha256(json.dumps(
        [config, ds_rev, model_rev, m["prompts"], files, chunks], sort_keys=True).encode()
    ).hexdigest()[:16]
    work.root.mkdir(parents=True, exist_ok=True)
    write_atomic(work.manifest_path, json.dumps(m, indent=1))

    work._m = m
    data_files = sorted({f for ci in range(len(chunks) - 1) for f in work.chunk_files(ci)})
    query_files = work.chunk_files(len(chunks) - 1)
    need = sorted(set(data_files) | set(query_files))
    log(f"plan {m['plan_id']} -> {work.manifest_path}")
    log(f"  data:    documents [0, {args.num_data:,}) in {len(chunks) - 1} chunks, "
        f"files {data_files[0]}..{data_files[-1]}")
    log(f"  queries: {args.num_queries:,} of documents [{args.num_data:,}, {total:,}), "
        f"seed {args.query_seed}, from {len(query_files)} files")
    log(f"  reads {len(need)} of {len(files)} parquet files "
        f"({sum(files[f]['size'] for f in need) / 1e9:.1f} GB)")


# --------------------------------------------------------------------------
# download
# --------------------------------------------------------------------------

def ensure_files(work: Work, file_indices, workers: int) -> None:
    """Download the given parquet files into <work-dir>/raw unless present."""
    todo = [fi for fi in sorted(set(file_indices)) if not work.file_ok(fi)]
    if not todo:
        return
    from huggingface_hub import hf_hub_download

    def fetch(fi: int) -> None:
        f = work.m["files"][fi]
        for attempt in range(6):
            try:
                t = time.time()
                hf_hub_download(work.m["config"]["dataset"], f["path"], repo_type="dataset",
                                revision=work.m["dataset_revision"], local_dir=work.raw)
                if not work.file_ok(fi):
                    raise OSError(f"{f['path']}: size differs from the plan")
                log(f"downloaded {f['path']} ({f['size'] / 1e9:.2f} GB, "
                    f"{f['size'] / 1e6 / (time.time() - t):.0f} MB/s)")
                return
            except Exception as e:  # network errors, rate limits: back off and retry
                if attempt == 5:
                    raise
                wait = 30 * 2 ** attempt
                log(f"download {f['path']} failed ({e!r}); retry in {wait}s")
                time.sleep(wait)

    log(f"downloading {len(todo)} parquet files "
        f"({sum(work.m['files'][fi]['size'] for fi in todo) / 1e9:.1f} GB)")
    with concurrent.futures.ThreadPoolExecutor(min(workers, len(todo))) as ex:
        list(ex.map(fetch, todo))


def cmd_download(args) -> None:
    work = Work(args.work_dir)
    chunks = parse_chunks(args.chunk, len(work.m["chunks"]))
    ensure_files(work, [fi for ci in chunks for fi in work.chunk_files(ci)], args.workers)
    log("all parquet files present")


# --------------------------------------------------------------------------
# embed
# --------------------------------------------------------------------------

def read_docs(work: Work, rows: np.ndarray, batch: int):
    """Yield (texts, ids) of the given sorted global rows, in order, ~batch at a time."""
    import pyarrow.parquet as pq

    texts, ids = [], []
    starts = np.array([f["start"] for f in work.m["files"]], dtype=np.int64)
    for fi, b, e in runs(work.file_index(rows)):
        pf = pq.ParquetFile(work.file_path(fi))
        md = pf.metadata
        rg_start = np.cumsum([0] + [md.row_group(g).num_rows for g in range(md.num_row_groups)])
        if rg_start[-1] != work.m["files"][fi]["rows"]:
            raise SystemExit(f"{work.file_path(fi)}: {rg_start[-1]} rows, plan says "
                             f"{work.m['files'][fi]['rows']}")
        local = rows[b:e] - starts[fi]
        for g, gb, ge in runs(np.searchsorted(rg_start, local, side="right") - 1):
            tbl = pf.read_row_group(g, columns=COLUMNS).take(local[gb:ge] - rg_start[g])
            texts += tbl.column("text").to_pylist()
            ids += tbl.column("id").to_pylist()
            if len(texts) >= batch:
                yield texts, ids
                texts, ids = [], []
    if texts:
        yield texts, ids


class Embedder:
    """EmbeddingGemma through sentence-transformers, batched by token count.

    Each batch goes through SentenceTransformer.tokenize and .forward, as in
    SentenceTransformer.encode; only the batching differs: documents are sorted
    by token count and a batch holds at most --batch-tokens (padded) tokens,
    instead of a fixed number of documents. The next batch is tokenized while
    the GPU runs the current one.
    """

    def __init__(self, model_dir: Path, dtype: str, max_seq_length: int,
                 batch_tokens: int, max_batch: int):
        import torch
        from sentence_transformers import SentenceTransformer
        from tokenizers import Tokenizer

        self.torch = torch
        self.model = SentenceTransformer(str(model_dir), device="cuda",
                                         model_kwargs={"dtype": getattr(torch, dtype)})
        self.model.max_seq_length = max_seq_length
        self.model.eval()
        self.dim = self.model.get_sentence_embedding_dimension()
        self.max_seq_length = max_seq_length
        self.batch_tokens = batch_tokens
        self.max_batch = max_batch
        # Documents beyond this many characters are cut before tokenization (only
        # to bound tokenizer work): a token covers far fewer than 32 characters,
        # so the first max_seq_length tokens are unchanged.
        self.clip_chars = 32 * max_seq_length
        # A private copy of the tokenizer, used only to measure lengths for batching.
        self.len_tok = Tokenizer.from_str(self.model.tokenizer.backend_tokenizer.to_str())
        self.len_tok.no_padding()
        self.len_tok.enable_truncation(max_seq_length)
        self.tokens = 0       # tokens embedded so far (without padding)
        self.truncated = 0    # documents cut at max_seq_length

    def _lengths(self, texts: list[str]) -> np.ndarray:
        enc = getattr(self.len_tok, "encode_batch_fast", self.len_tok.encode_batch)
        out = np.empty(len(texts), dtype=np.int64)
        for s in range(0, len(texts), 4096):
            out[s:s + 4096] = [len(e) for e in enc(texts[s:s + 4096])]
        return out

    def _launch(self, features: dict, prompt_length):
        torch = self.torch
        features = {k: v.to(self.model.device, non_blocking=True) for k, v in features.items()}
        if prompt_length is not None:
            features["prompt_length"] = prompt_length
        with torch.inference_mode():
            return self.model.forward(features)["sentence_embedding"]

    def _finish(self, emb) -> np.ndarray:
        emb = self.torch.nn.functional.normalize(emb.float(), p=2, dim=1)
        return emb.cpu().numpy()

    def _run(self, texts, idx, out, prompt_length) -> None:
        """Embed texts[idx] into out[idx] synchronously, halving the batch on OOM."""
        torch = self.torch
        try:
            feats = self.model.tokenize([texts[i] for i in idx])
            out[idx] = self._finish(self._launch(feats, prompt_length))
        except torch.OutOfMemoryError:
            if len(idx) == 1:
                raise
            torch.cuda.empty_cache()
            h = len(idx) // 2
            self._run(texts, idx[:h], out, prompt_length)
            self._run(texts, idx[h:], out, prompt_length)

    def encode(self, texts: list[str], prompt: str) -> np.ndarray:
        texts = [prompt + t[:self.clip_chars] for t in texts]
        # Passed to pooling as encode() does; EmbeddingGemma pools the prompt too, so unused.
        get_len = getattr(self.model, "_get_prompt_length", None)
        prompt_length = get_len(prompt) if prompt and get_len else None
        lens = self._lengths(texts)
        self.tokens += int(lens.sum())
        self.truncated += int((lens >= self.max_seq_length).sum())

        order = np.argsort(-lens, kind="stable")
        batches, i = [], 0
        while i < len(order):
            n = max(1, min(self.max_batch, self.batch_tokens // int(lens[order[i]])))
            batches.append(order[i:i + n])
            i += n

        out = np.empty((len(texts), self.dim), dtype=np.float32)
        pending = None
        for idx in batches:
            feats = self.model.tokenize([texts[i] for i in idx])  # overlaps the GPU
            if pending is not None:
                out[pending[0]] = self._finish(pending[1])
                pending = None
            try:
                pending = (idx, self._launch(feats, prompt_length))
            except self.torch.OutOfMemoryError:
                self.torch.cuda.empty_cache()
                self.batch_tokens = max(self.max_seq_length, self.batch_tokens * 3 // 4)
                log(f"CUDA OOM on a batch of {len(idx)}; --batch-tokens now {self.batch_tokens}")
                self._run(texts, idx, out, prompt_length)
        if pending is not None:
            out[pending[0]] = self._finish(pending[1])
        return out


def embed_chunk(work: Work, ci: int, emb: Embedder, args) -> None:
    c = work.m["chunks"][ci]
    if work.chunk_info(ci):
        log(f"{c['name']}: done")
        return
    ensure_files(work, work.chunk_files(ci), args.download_workers)
    torch = emb.torch
    rows = work.chunk_rows(ci)
    prompt = work.m["prompts"]["query" if c["kind"] == "query" else "data"]
    log(f"{c['name']}: {len(rows):,} documents (rows {rows[0]:,}..{rows[-1]:,}) "
        f"on {torch.cuda.get_device_name()}")

    out = np.empty((len(rows), emb.dim), dtype=np.float32)
    ids: list[str] = []
    tokens0, trunc0 = emb.tokens, emb.truncated
    t0 = last = time.time()
    for texts, batch_ids in read_docs(work, rows, args.read_batch):
        out[len(ids):len(ids) + len(texts)] = emb.encode(texts, prompt)
        ids += batch_ids
        now = time.time()
        if now - last >= args.log_every or len(ids) == len(rows):
            rate = len(ids) / (now - t0)
            log(f"{c['name']}: {len(ids):,}/{len(rows):,} documents, {rate:.0f} docs/s, "
                f"{(emb.tokens - tokens0) / (now - t0):,.0f} tokens/s, "
                f"ETA {(len(rows) - len(ids)) / rate / 60:.1f} min")
            last = now
    if len(ids) != len(rows):
        raise SystemExit(f"{c['name']}: read {len(ids)} documents, expected {len(rows)}")
    if not np.isfinite(out).all():
        raise SystemExit(f"{c['name']}: non-finite embeddings")
    seconds = time.time() - t0

    work.emb.mkdir(parents=True, exist_ok=True)
    npy_tmp = work.out(ci, f"npy.{os.getpid()}.tmp")
    with open(npy_tmp, "wb") as f:
        np.save(f, out)
    os.replace(npy_tmp, work.out(ci, "npy"))
    write_atomic(work.out(ci, "ids"), "".join(i + "\n" for i in ids))
    import sentence_transformers
    import transformers
    info = {
        "name": c["name"], "plan_id": work.m["plan_id"], "count": len(rows), "dim": emb.dim,
        "first_row": int(rows[0]), "last_row": int(rows[-1]),
        "seconds": round(seconds, 1), "docs_per_s": round(len(rows) / seconds, 1),
        "tokens": emb.tokens - tokens0, "truncated": emb.truncated - trunc0,
        "norm_min": float(np.linalg.norm(out, axis=1).min()),
        "host": socket.gethostname(), "gpu": torch.cuda.get_device_name(),
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                     "sentence_transformers": sentence_transformers.__version__},
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    write_atomic(work.out(ci, "json"), json.dumps(info, indent=1))  # marks the chunk done
    log(f"{c['name']}: done in {seconds / 60:.1f} min ({info['docs_per_s']:.0f} docs/s, "
        f"{info['truncated']} truncated at {emb.max_seq_length} tokens)")


def claim(work: Work, ci: int):
    """Lock chunk ci for this process, or None if another worker holds it.

    The lock is an flock on <work-dir>/emb/<chunk>.lock: it is released when the
    file is closed or the process dies, so a crashed worker leaves no stale lock.
    """
    import fcntl
    work.emb.mkdir(parents=True, exist_ok=True)
    f = open(work.out(ci, "lock"), "a")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return f
    except BlockingIOError:
        f.close()
        return None


def embed_worker(args) -> None:
    """Embed every chunk of --chunk that is neither done nor claimed by another worker."""
    work = Work(args.work_dir)
    emb, busy = None, 0
    for ci in parse_chunks(args.chunk, len(work.m["chunks"])):
        if work.chunk_info(ci):
            continue
        lock = claim(work, ci)
        if lock is None:
            busy += 1
            continue
        with lock:
            if work.chunk_info(ci):  # finished by another worker meanwhile
                continue
            if emb is None:
                import torch
                if not torch.cuda.is_available():
                    raise SystemExit("embed needs a CUDA GPU")
                torch.set_num_threads(args.threads)
                cfg = work.m["config"]
                emb = Embedder(work.model, cfg["dtype"], cfg["max_seq_length"],
                               args.batch_tokens, args.max_batch)
            embed_chunk(work, ci, emb, args)
    log(f"no chunks left to claim ({busy} were in progress on other workers)")


def cmd_embed(args) -> None:
    if not args.parallel:
        embed_worker(args)
        return
    # One worker process per visible GPU; workers claim chunks from each other.
    import subprocess
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    gpus = visible.split(",") if visible else subprocess.run(
        ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
        capture_output=True, text=True, check=True).stdout.split()
    if not gpus:
        raise SystemExit("no GPUs visible")
    threads = max(1, args.threads // len(gpus))
    argv = [a for a in sys.argv if a != "--parallel"] + ["--threads", str(threads)]
    log(f"{len(gpus)} workers on GPUs {','.join(gpus)} of {socket.gethostname()}")
    procs = [subprocess.Popen([sys.executable] + argv, env={
        **os.environ, "CUDA_VISIBLE_DEVICES": g, "RAYON_NUM_THREADS": str(threads),
        "FINEWEB_WORKER": f"{socket.gethostname()}:gpu{g}"}) for g in gpus]
    codes = [p.wait() for p in procs]
    if any(codes):
        raise SystemExit(f"worker exit codes {codes}")


# --------------------------------------------------------------------------
# status
# --------------------------------------------------------------------------

def cmd_status(args) -> None:
    work = Work(args.work_dir)
    chunks = work.m["chunks"]
    infos = [work.chunk_info(ci) for ci in range(len(chunks))]
    missing = [ci for ci, info in enumerate(infos) if info is None]
    if args.missing:
        print(format_ranges(missing))
        return
    done = [i for i in infos if i]
    docs = sum(i["count"] for i in done)
    total = sum(c["count"] for c in chunks)
    print(f"plan {work.m['plan_id']}: {len(done)}/{len(chunks)} chunks, "
          f"{docs:,}/{total:,} documents embedded")
    if done:
        gpu_s = sum(i["seconds"] for i in done)
        rate = docs / gpu_s
        print(f"  {rate:.0f} docs/s per GPU on average, {gpu_s / 3600:.1f} GPU-hours so far, "
              f"~{(total - docs) / rate / 3600:.1f} GPU-hours to go")
    if missing:
        print(f"  missing chunks: {format_ranges(missing)}")


# --------------------------------------------------------------------------
# merge
# --------------------------------------------------------------------------

def bin_ok(path: Path, n: int, dim: int) -> bool:
    if not path.exists() or path.stat().st_size != 8 + n * dim * 4:
        return False
    with open(path, "rb") as f:
        return struct.unpack("<II", f.read(8)) == (n, dim)


def write_bin(work: Work, cis: list[int], path: Path, force: bool) -> None:
    infos = [work.chunk_info(ci) for ci in cis]
    n, dim = sum(i["count"] for i in infos), infos[0]["dim"]
    ids_path = path.with_name(path.stem + "_ids.txt")
    if bin_ok(path, n, dim) and ids_path.exists() and not force:
        log(f"{path} exists ({n:,} x {dim}); skipping (--force rewrites it)")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    log(f"writing {path}: {n:,} x {dim} float32 ({8 + n * dim * 4:,} bytes)")
    tmp = path.with_name(f".{path.name}.tmp")
    t0, norm_lo, norm_hi = time.time(), np.inf, 0.0
    with open(tmp, "wb") as f:
        f.write(struct.pack("<II", n, dim))
        for ci, info in zip(cis, infos):
            a = np.load(work.out(ci, "npy"), mmap_mode="r")
            if a.shape != (info["count"], dim) or a.dtype != np.float32:
                raise SystemExit(f"{work.out(ci, 'npy')}: {a.shape} {a.dtype}, "
                                 f"expected ({info['count']}, {dim}) float32")
            for s in range(0, len(a), 1 << 16):
                block = np.ascontiguousarray(a[s:s + (1 << 16)], dtype="<f4")
                if not np.isfinite(block).all():
                    raise SystemExit(f"{work.out(ci, 'npy')}: non-finite values")
                norms = np.linalg.norm(block, axis=1)
                norm_lo, norm_hi = min(norm_lo, norms.min()), max(norm_hi, norms.max())
                f.write(block.data)
        f.flush()
        os.fsync(f.fileno())
    if not bin_ok(tmp, n, dim):
        raise SystemExit(f"{tmp}: wrong size after writing")
    # Spot-check rows of the written file against the chunks.
    written = np.memmap(tmp, dtype="<f4", mode="r", offset=8, shape=(n, dim))
    rng, base = np.random.default_rng(0), 0
    for ci, info in zip(cis, infos):
        a = np.load(work.out(ci, "npy"), mmap_mode="r")
        for r in rng.integers(0, len(a), size=min(8, len(a))):
            if not np.array_equal(written[base + r], a[r]):
                raise SystemExit(f"{tmp}: row {base + r} differs from {work.out(ci, 'npy')}")
        base += len(a)
    del written
    os.replace(tmp, path)

    ids_tmp = ids_path.with_name(f".{ids_path.name}.tmp")
    count = 0
    with open(ids_tmp, "w") as f:
        for ci in cis:
            text = work.out(ci, "ids").read_text()
            count += text.count("\n")
            f.write(text)
    if count != n:
        raise SystemExit(f"{ids_tmp}: {count} ids, expected {n}")
    os.replace(ids_tmp, ids_path)
    log(f"wrote {path} and {ids_path.name} in {time.time() - t0:.0f}s "
        f"(norms {norm_lo:.4f}..{norm_hi:.4f})")


def cmd_merge(args) -> None:
    work = Work(args.work_dir)
    chunks = work.m["chunks"]
    missing = [ci for ci in range(len(chunks)) if not work.chunk_info(ci)]
    if missing:
        raise SystemExit(f"chunks not embedded yet: {format_ranges(missing)}")
    cfg = work.m["config"]
    millions = f"{cfg['num_data'] / 1e6:g}M"
    out_dir = Path(args.out_dir or work.root)
    data_out = Path(args.data_out or out_dir / f"{millions}_float.bin")
    query_out = Path(args.query_out or out_dir / f"{millions}_query.bin")
    write_bin(work, [ci for ci, c in enumerate(chunks) if c["kind"] == "data"], data_out, args.force)
    write_bin(work, [ci for ci, c in enumerate(chunks) if c["kind"] == "query"], query_out, args.force)


# --------------------------------------------------------------------------

def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work-dir", required=True,
                   help="manifest, parquet files, model, and chunk embeddings")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("plan", help="fix the documents, queries, and chunks; download the model")
    s.add_argument("--dataset", default=DATASET)
    s.add_argument("--dataset-revision", default="main")
    s.add_argument("--subset", default=SUBSET, help="directory of parquet files in the dataset")
    s.add_argument("--max-files", type=int, default=0,
                   help="use only the first N parquet files (0 = all; for tests)")
    s.add_argument("--num-data", type=int, default=80_000_000)
    s.add_argument("--num-queries", type=int, default=10_000)
    s.add_argument("--query-seed", type=int, default=0)
    s.add_argument("--chunk-rows", type=int, default=0,
                   help="split files into chunks of at most N documents (0 = one chunk per file)")
    s.add_argument("--model", default=MODEL)
    s.add_argument("--model-revision", default="main")
    s.add_argument("--prompt-name", default="document", help="model prompt for data documents")
    s.add_argument("--query-prompt-name", default="document", help="model prompt for queries")
    s.add_argument("--max-seq-length", type=int, default=2048)
    s.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    s.set_defaults(func=cmd_plan)

    s = sub.add_parser("download", help="prefetch the parquet files")
    s.add_argument("--chunk", default="all", help="'all' or e.g. '0-9,query'")
    s.add_argument("--workers", type=int, default=8)
    s.set_defaults(func=cmd_download)

    s = sub.add_parser("embed", help="embed chunks on the GPU")
    s.add_argument("--chunk", default="all", help="'all', an index, or e.g. '0-9,query'")
    s.add_argument("--parallel", action="store_true",
                   help="run one worker per visible GPU (workers share the chunks)")
    s.add_argument("--batch-tokens", type=int, default=131072,
                   help="max padded tokens per GPU batch")
    s.add_argument("--max-batch", type=int, default=1024, help="max documents per GPU batch")
    s.add_argument("--read-batch", type=int, default=16384,
                   help="documents read, length-sorted, and embedded together")
    s.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    s.add_argument("--download-workers", type=int, default=8)
    s.add_argument("--log-every", type=float, default=60, help="seconds between progress lines")
    s.set_defaults(func=cmd_embed)

    s = sub.add_parser("status", help="show embedded and missing chunks")
    s.add_argument("--missing", action="store_true",
                   help="print only the missing chunk indices, as a Slurm --array list")
    s.set_defaults(func=cmd_status)

    s = sub.add_parser("merge", help="write the .bin files from the chunks")
    s.add_argument("--out-dir", help="directory for <N>M_float.bin and <N>M_query.bin "
                   "(default: the work dir)")
    s.add_argument("--data-out", help="data .bin path (overrides --out-dir)")
    s.add_argument("--query-out", help="query .bin path (overrides --out-dir)")
    s.add_argument("--force", action="store_true", help="rewrite existing outputs")
    s.set_defaults(func=cmd_merge)

    args = p.parse_args()
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")  # keep batch logs readable
    if args.cmd == "embed":
        # The tokenizer's thread pool defaults to every core of the node.
        os.environ.setdefault("RAYON_NUM_THREADS", str(args.threads))
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())

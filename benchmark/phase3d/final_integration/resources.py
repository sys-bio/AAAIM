"""Generate and verify the production CPU document matrix for regression replay."""
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
import argparse
import ctypes
import json
import os
import sys

HERE = Path(__file__).resolve().parent
WORKTREE = HERE.parents[2]
sys.path.insert(0, str(WORKTREE))
sys.path.append(str(Path(sys.base_prefix) / "Lib/site-packages"))
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")

from core.reaction import retrieval

ARCHIVE = "benchmark/dist/aaaim-phase3b-selected-epoch1-inference.zip"
CASE = "benchmark/case_studies/may_sershen_retrieval_ablation"
CATALOG = WORKTREE / "data/kegg/kegg_reaction_features.lzma"
CACHE = HERE / "_cache"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")


def require(path, digest):
    if retrieval.sha256(path) != digest:
        raise ValueError(f"Frozen artifact mismatch: {path}")


def peak_working_set():
    if os.name != "nt":
        return None
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (n, ctypes.c_size_t) for n in ("peak", "working", "peak_paged", "paged",
                                           "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile")]
    data = Counters()
    data.cb = ctypes.sizeof(data)
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    proc = ctypes.windll.psapi.GetProcessMemoryInfo
    proc.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
    return int(data.peak) if proc(kernel.GetCurrentProcess(), ctypes.byref(data), data.cb) else None


def configure():
    import torch
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(8)
    threadpool_limits(limits=4, user_api="blas")
    return torch


def identity(root):
    import numpy as np
    import torch
    enc = root / CASE / "_cache/encoder"
    require(root / ARCHIVE, retrieval.ARCHIVE_SHA256)
    require(CATALOG, retrieval.CATALOG_SHA256)
    retrieval.verify_model_dir(enc)
    resources = retrieval.RetrievalResources(str(CATALOG), str(enc))
    return resources, {
        "archive_sha256": retrieval.ARCHIVE_SHA256, "manifest_sha256": retrieval.MANIFEST_SHA256,
        "checkpoint_sha256": retrieval.sha256(enc / "model.safetensors"),
        "tokenizer_sha256": retrieval.sha256(enc / "tokenizer.json"),
        "tokenizer_config_sha256": retrieval.sha256(enc / "tokenizer_config.json"),
        "catalog_sha256": retrieval.CATALOG_SHA256, "document_template": retrieval.CONFIG["document_template"],
        "device": "cpu", "dtype": "float32", "batch_size": resources.batch_size, "cpu_threads": 8,
        "blas_threads": 4, "max_length": retrieval.CONFIG["max_length"], "pooling": retrieval.CONFIG["pooling"],
        "normalization": retrieval.CONFIG["normalization"], "torch": str(torch.__version__),
        "transformers": version("transformers"), "numpy": np.__version__}


def build_matrix(root):
    import numpy as np
    configure()
    resources, state = identity(root)
    CACHE.mkdir(exist_ok=True)
    start = perf_counter()
    worker = retrieval.ReactionRetriever(resources)
    elapsed = perf_counter() - start
    matrix = CACHE / "production_documents.npy"
    np.save(matrix, worker.embeddings)
    save(CACHE / "production_documents.json", {"identity": state, "matrix_sha256": retrieval.sha256(matrix),
                                             "shape": list(worker.embeddings.shape), "seconds": elapsed,
                                             "peak_working_set": peak_working_set()})
    print(f"Production CPU catalog and document vectors generated in {elapsed:.1f}s.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reviewed_checkout", type=Path)
    build_matrix(parser.parse_args().reviewed_checkout.resolve())

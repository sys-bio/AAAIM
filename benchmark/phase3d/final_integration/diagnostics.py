"""Explain rank-position drift and verify the inference export's model tensors."""
from pathlib import Path
import argparse

from resources import CASE, HERE, configure, read, require, save
from replay import MAY, METHODS, get_key, matrix_worker, read_research_ranks, jsonl, rows, sha, table

import numpy as np


def run(root, query_tree):
    torch = configure()
    from safetensors.torch import load_file
    state = read(HERE / "resource_manifest.json")
    model_dir = root / CASE / "_cache/encoder"
    config = read(model_dir / "inference_config.json")
    selected = read(root / "benchmark/phase3/phase3b_full/selected_checkpoint.json")["selected_checkpoint"]
    assert config["selected_epoch"] == selected["epoch"] == 1
    assert config["source_checkpoint"]["sha256"] == selected["sha256"]
    training_pt = root / selected["path"]
    require(training_pt, selected["sha256"])
    archive_weights = model_dir / "model.safetensors"
    require(archive_weights, state["identity"]["checkpoint_sha256"])
    trained = torch.load(training_pt, map_location="cpu", weights_only=True)["model_state"]
    exported = load_file(str(archive_weights))
    assert trained.keys() == exported.keys()
    assert all(torch.equal(trained[name], exported[name]) for name in trained)
    save(HERE / "checkpoint_equivalence.json", {
        "selected_epoch": 1, "training_checkpoint_sha256": selected["sha256"],
        "export_sha256": state["identity"]["checkpoint_sha256"],
        "tensor_count": len(exported), "weights_exact": True,
        "archive_sha256": state["identity"]["archive_sha256"]})
    del trained, exported
    research = query_tree / "benchmark/phase3d/query_representation"
    ec_dir = HERE.parent / "ec_eligibility"
    repro = read(research / "provenance.json")
    worker, _ = matrix_worker(root)
    ids = worker.ids
    with np.load(HERE / "production_top100.npz") as archived:
        assert archived["ids"].tolist() == ids
        idx = {tuple(k): i for i, k in enumerate(archived["keys"])}
        current = {method: archived[method] for method in METHODS}
    frozen = read_research_ranks(research, ec_dir, repro, read(ec_dir / "provenance.json"), set(idx), ids)
    ids_idx = {kid: i for i, kid in enumerate(ids)}
    query_rows = [r for r in jsonl(research / "queries.jsonl.gz") if r["split"] != "train"]
    dense_queries = {get_key(r): r["text"] for r in query_rows if r["mode"] == "Q2"}
    historical = read(HERE.parent / "integration/provenance.json")
    old_matrix = next(p for p in (root / CASE / "_cache").glob("documents_*.npy")
                      if repro["document_embeddings_sha256"] == historical["document_embeddings_sha256"]
                      and sha(p) == repro["document_embeddings_sha256"])
    old_vecs = np.load(old_matrix)
    assert old_vecs.shape == worker.embeddings.shape and old_vecs.dtype == worker.embeddings.dtype
    research_batches = {}
    ec_dense = list(dict.fromkeys(r["dense"] for r in jsonl(ec_dir / "queries.jsonl.gz")))
    archived_tensors = {r["tensor_sha256"] for r in query_rows if r["mode"] == "Q1"}
    fresh_queries = {}
    for r in query_rows:
        if r["tensor_sha256"] not in archived_tensors:
            fresh_queries.setdefault(r["tensor_sha256"], r["text"])
    for texts in (ec_dense, list(fresh_queries.values())):
        for i in range(0, len(texts), 32):
            batch = texts[i:i + 32]
            research_batches.update({q: (batch, j) for j, q in enumerate(batch)})
    reproduced = set()
    differences = []
    for k, i in sorted(idx.items()):
        for method in METHODS:
            act = [ids[p] for p in current[method][i]]
            ref = frozen[k][method][:100]
            if act == ref:
                continue
            new_pos, old_pos = ({kid: pos for pos, kid in enumerate(x, 1)} for x in (act, ref))
            details = {}
            if method == "dense":
                vec = worker.encode([dense_queries[k]])[0]
                now = worker.embeddings @ vec
                previous_matrix_same_query = old_vecs @ vec
                batch, position = research_batches[dense_queries[k]]
                original_scores = old_vecs @ worker.encode(batch)[position]
                if [ids[p] for p in np.argsort(-original_scores, kind="stable")[:100]] == ref:
                    reproduced.add(k)
                details = {kid: (float(now[ids_idx[kid]]), float(previous_matrix_same_query[ids_idx[kid]]),
                                 float(original_scores[ids_idx[kid]]))
                           for kid in set(act) | set(ref)}
            for kid in sorted(set(act) | set(ref)):
                if new_pos.get(kid) != old_pos.get(kid):
                    scores = details.get(kid, (None, None, None))
                    differences.append({"model_id": k[0], "reaction_id": k[1], "method": method,
                        "research_rank": old_pos.get(kid), "production_rank": new_pos.get(kid),
                        "candidate": kid, "production_single_query_score": scores[0],
                        "research_matrix_with_same_single_query_score": scores[1],
                        "research_matrix_with_padded_query_score": scores[2]})
    table("rank_position_differences.csv", differences)
    save(HERE / "numerical_diagnostics.json", {"research_document_sha256": repro["document_embeddings_sha256"],
        "production_document_sha256": state["matrix_sha256"],
        "max_absolute_document_vector_difference": float(np.max(np.abs(worker.embeddings - old_vecs))),
        "dense_top100_changed_rows": len({(r["model_id"], r["reaction_id"]) for r in differences if r["method"] == "dense"}),
        "rrf_top100_changed_rows": len({(r["model_id"], r["reaction_id"]) for r in differences if r["method"] == "rrf"}),
        "dense_top100_reproduced_under_research_batching": [list(k) for k in sorted(reproduced)],
        "scope": "Matrix substitution is diagnostic only; production ranks use fresh CPU documents."})
    compare_cuda(research)
    print("Selected training/export weights checked; exact changed rank positions recorded.", flush=True)


def compare_cuda(research):
    cuda = {}
    names = {"validation": "reaction_level_results.csv", MAY: "may_sershen_results.csv"}
    hashes = {}
    for pop, name in names.items():
        path = research / "fine_tuning" / name
        hashes[name] = sha(path)
        for r in rows(path):
            if r["configuration"] == "Phase3B_Q2" and r["policy"] == "P1":
                cuda[get_key(r)] = r
    assert len(cuda) == 991
    differences = []
    for pop, name in (("validation", "validation_regressions.csv"), (MAY, "may_sershen_regressions.csv")):
        for row in rows(HERE / name):
            reference = cuda[get_key(row)]
            differences.append({"model_id": row["model_id"], "reaction_id": row["reaction_id"], "population": pop,
                "dense_rank_cpu": row["production_dense_rank"], "dense_rank_cuda": reference["dense_rank"],
                "rrf_rank_cpu": row["production_rrf_rank"], "rrf_rank_cuda": reference["rrf_rank"],
                "rrf_top10_order_exact": row["production_rrf_top10"] == reference["rrf_top10"]})
    table("cuda_float32_comparison.csv", differences)
    save(HERE / "cuda_float32_source.json", hashes)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("reviewed_checkout", type=Path)
    cli.add_argument("research_worktree", type=Path)
    args = cli.parse_args()
    run(args.reviewed_checkout.resolve(), args.research_worktree.resolve())

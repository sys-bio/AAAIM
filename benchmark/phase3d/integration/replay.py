"""Offline Phase 3D.6 replay. Pass the root containing the reviewed Phase 3D artifacts."""
import argparse
from collections import defaultdict
import csv
import gzip
from importlib.metadata import version
import json
import lzma
import os
from pathlib import Path
import pickle
import platform
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
INTEGRATION = HERE.parents[2]
sys.path.insert(0, str(INTEGRATION))
sys.path.append(str(Path(sys.base_prefix) / "Lib/site-packages"))
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from core.reaction import grounded, retrieval
from core.reaction.query_enrichment import ECClaim, PRESETS, REACTION_ROLES, ReactionContext, chemical_participant, load_chemical_resources
from core.reaction.species_evidence import build_queries

NAMES = dict(zip(PRESETS, ("Baseline", "Shared A", "Hybrid B/A", "Shared AC", "Hybrid BC/A")))
METHODS = ("bm25", "biencoder", "rrf")
sha = retrieval.sha256


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def jsonl(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def save(name, data):
    (HERE / name).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def table(name, rows):
    pd.DataFrame(rows).to_csv(HERE / name, index=False, lineterminator="\n")


def key(row):
    return row["model_id"], row["reaction_id"]


def require(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Frozen input changed: {path}")


def first_rank(ranking, refs):
    return next((i for i, kid in enumerate(ranking, 1) if kid in refs), None)


def hit(rank, k=10):
    return rank is not None and rank <= k


def main(root):
    started = perf_counter()
    torch.set_num_threads(8)
    threadpool_limits(limits=4, user_api="blas")
    phase = root / "benchmark/phase3d"
    val, audit_dir = phase / "validation", phase / "metadata_audit"
    case = root / "benchmark/case_studies/may_sershen_retrieval_ablation"
    # The earlier audited helpers frame mixed input rows by key before decoding payloads.
    sys.path.extend((str(root), str(val), str(audit_dir)))
    from evaluate import permitted, truth_for

    allowed = permitted()
    freeze = read_json(val / "ranking_freeze.json")
    for name, digest in freeze["files"].items():
        require(val / name, digest)
    val_prov = read_json(val / "provenance.json")
    require(audit_dir / "participant_metadata.csv", val_prov["audit_projections_sha256"]["participant_metadata.csv"])
    expected = {(key(row), row["fields"]): row["query"] for row in jsonl(val / "queries.jsonl.gz")}
    assert {k for k, _ in expected} == set(allowed) and len(expected) == 969 * 7
    indexes = {(key(r), r["configuration"]): r for r in jsonl(val / "ranking_index.jsonl.gz")}
    assert {k for k, _ in indexes} == set(allowed)
    participants, claims = defaultdict(list), defaultdict(list)

    resource_start = perf_counter()
    labels, mapping, chemical_provenance = load_chemical_resources()
    chem_seconds = perf_counter() - resource_start
    mapping_manifest = read_json(audit_dir / "mapping_resource_manifest.json")["local_files"]
    for name, resource in (("chebi_labels", "data/chebi/chebi2label.lzma"),
                           ("chebi_to_kegg", "data/kegg/chebi_to_kegg_map.lzma")):
        assert chemical_provenance[name]["sha256"] == mapping_manifest[resource]
    phase_start = perf_counter()
    for row in csv_rows(audit_dir / "participant_metadata.csv"):
        k = key(row)
        if row["split"] != "validation":
            assert row["split"] == "train"
            continue
        assert k in allowed
        if row["chemical_proxy"] == row["baseline_participant"] == "True" and row["stoichiometry_kind"] != "math":
            evidence = {"chebi": row["qualifier_checked_chebi"].split("|") if row["qualifier_checked_chebi"] else [],
                        "kegg_compound": row["direct_kegg"].split("|") if row["direct_kegg"] else [],
                        "name": row["baseline_species_name"], "conflicting_identifiers": []}
            if row["unsupported"] == "True":
                evidence["chebi"] = []
            participants[k].append(chemical_participant(row["species_id"], row["role"],
                                   float(row["stoichiometry_attribute"]), row["compartment"],
                                   evidence, labels, mapping))
    for row in csv_rows(val / "ec_provenance_ledger.csv"):
        k = key(row)
        if row["split"] != "validation":
            assert row["split"] == "train"
            continue
        assert k in allowed
        source = row["source"]
        claims[k].append(ECClaim(row["ec"], source, row["associated_id"], row["provenance"],
                                 row["ec_resource"], role_label=f"role={REACTION_ROLES.get(source, 'excluded')}",
                                 eligible_source=row["eligible_assisted"] == "True"))
    extraction_seconds = perf_counter() - phase_start
    timings = [{"population": "validation", "preset": "all", "stage": "chemical_resource_load", "seconds": chem_seconds},
               {"population": "validation", "preset": "all", "stage": "verified_projection_extraction",
                "seconds": extraction_seconds}]
    plan, parity = {}, []
    for preset, fields in PRESETS.items():
        t = perf_counter()
        plan[preset] = {}
        for k in sorted(allowed):
            context = ReactionContext(tuple(participants[k]), tuple(claims[k]))
            plan[preset][k] = context.queries(expected[k, ""], preset)
            assert all(q.startswith(expected[k, ""]) for q in plan[preset][k])
            for method, field, query in zip(METHODS, fields, plan[preset][k]):
                if query != expected[k, field]:
                    parity.append({"preset": preset, "method": method, "model_id": k[0], "reaction_id": k[1],
                                   "integrated": query, "historical": expected[k, field]})
            if preset == "hybrid-bc-a" and not any(claim.eligible for claim in claims[k]):
                assert plan[preset][k] == plan["hybrid-b-a"][k]
        timings.append({"population": "validation", "preset": preset, "stage": "query_construction",
                        "seconds": perf_counter() - t})
    if parity:
        table("query_differences.csv", parity)
    else:
        (HERE / "query_differences.csv").unlink(missing_ok=True)

    may_prov = read_json(case / "provenance.json")
    for row in may_prov["assets"]:
        if row["path"].endswith(("final_species.csv", "MaySershenTBME2016_reaction_assessment.xml")):
            require(root / row["path"], row["sha256"])
    reviewed = pd.read_csv(case / "inputs/final_species.csv", dtype=str).fillna("")
    reviewed["annotation"] = reviewed.reaction_input_annotation.where(reviewed.reaction_input == "yes", "")
    may_model = case / "inputs/MaySershenTBME2016_reaction_assessment.xml"
    t = perf_counter()
    may_base = {r["reaction_id"]: r for r in build_queries(may_model, reviewed)}
    base_time = perf_counter() - t
    may_plan = {}
    with (case / "queries.jsonl").open(encoding="utf-8") as handle:
        may_old_queries = {(r["reaction_id"], r["condition"]): r["query"] for r in map(json.loads, handle)}
    may_parity = []
    for preset in PRESETS:
        t = perf_counter()
        rows = build_queries(may_model, reviewed, enrichment=preset) if preset != "baseline" else may_base.values()
        may_plan[preset] = {}
        for r in rows:
            ext = r.get("query_enrichment", {})
            assert r["query"] == may_base[r["reaction_id"]]["query"]
            may_plan[preset][r["reaction_id"]] = (ext.get("bm25_query", r["query"]), ext.get("dense_query", r["query"]))
            for method, field, query in zip(METHODS, PRESETS[preset], may_plan[preset][r["reaction_id"]]):
                previous = may_old_queries[r["reaction_id"], field or "Baseline"]
                if query != previous:
                    may_parity.append({"preset": preset, "method": method, "reaction_id": r["reaction_id"],
                                       "integrated": query, "historical": previous})
        timings.append({"population": "May-Sershen", "preset": preset, "stage": "native_SBML_context_and_queries",
                        "seconds": base_time if preset == "baseline" else perf_counter() - t})
    assert len(may_base) == 22
    if may_parity:
        table("may_query_differences.csv", may_parity)

    t = perf_counter()
    enc = case / "_cache/encoder"
    catalog_path = INTEGRATION / "data/kegg/kegg_reaction_features.lzma"
    require(catalog_path, retrieval.CATALOG_SHA256)
    with lzma.open(catalog_path, "rb") as stream:
        catalog = pickle.load(stream)
    retrieval.verify_model_dir(enc)
    emb = next(p for p in (case / "_cache").glob("documents_*.npy") if sha(p) == may_prov["document_embeddings_sha256"])
    engine = object.__new__(retrieval.ReactionRetriever)
    engine.catalog = catalog
    engine.ids = sorted(catalog)
    engine.embeddings = np.load(emb)
    assert engine.embeddings.shape == (12312, 384) and engine.embeddings.dtype == np.float32
    engine.resources = retrieval.RetrievalResources(str(catalog_path), str(enc), batch_size=32)
    engine.model, engine.tokenizer = retrieval.load_encoder(str(enc), "cpu")
    engine.bm25 = retrieval.BM25([{"kegg_id": kid, "text": retrieval.document_text(kid, catalog[kid])}
                                  for kid in engine.ids])
    fixture = read_json(enc / "inference_fixture.json")
    docs = engine.encode([d["text"] for d in fixture["documents"]])
    fixture_ids = [d["id"] for d in fixture["documents"]]
    assert [[fixture_ids[i] for i in np.argsort(-v, kind="stable")]
            for v in engine.encode(fixture["queries"]) @ docs.T] == fixture["expected_rankings"]
    timings.append({"population": "all", "preset": "all", "stage": "catalog_encoder_vectors_load_and_fixture",
                    "seconds": perf_counter() - t})

    all_pairs = [pair for plans in (plan, may_plan) for config in plans.values() for pair in config.values()]
    bq, dq = (list(dict.fromkeys(pair[i] for pair in all_pairs)) for i in range(2))
    print(f"Ranking {len(bq)} lexical and {len(dq)} dense unique queries; {len(parity)} query differences", flush=True)
    dense, lexical, dense_time, lexical_time = {}, {}, {}, {}
    for start in range(0, len(dq), 32):
        batch = dq[start:start + 32]
        t = perf_counter()
        vectors = engine.encode(batch)
        encoding = (perf_counter() - t) / len(batch)
        for q, v in zip(batch, vectors):
            t = perf_counter()
            dense[q] = engine.dense_ranking(v)
            dense_time[q] = encoding + perf_counter() - t
    for q in bq:
        t = perf_counter()
        lexical[q] = engine.bm25.rank(q)
        lexical_time[q] = perf_counter() - t
    token_counts = {q: len(ids) for q, ids in zip(dq, engine.tokenizer(dq, truncation=False, verbose=False)["input_ids"])}
    lengths, compiled = [], {}
    ids = engine.ids
    for population, plans in (("validation", plan), ("May-Sershen", may_plan)):
        for preset, queries in plans.items():
            lexical_s = sum(lexical_time[q] for q, _ in queries.values())
            dense_s = sum(dense_time[q] for _, q in queries.values())
            t = perf_counter()
            for k, (left, right) in queries.items():
                bm, bi = lexical[left], dense[right]
                fused = retrieval.fusion([bm, bi], ids)
                compiled[population, preset, k] = (bm, bi, fused[:100])
                lengths.append({"population": population, "preset": preset, "model_id": k[0] if isinstance(k, tuple) else "",
                                "reaction_id": k[1] if isinstance(k, tuple) else k, "bm25_tokens": len(retrieval.tokenise(left)),
                                "dense_wordpieces": token_counts[right], "dense_truncated": token_counts[right] > 256})
            fusion_s = perf_counter() - t
            for stage, seconds in (("BM25", lexical_s), ("dense", dense_s), ("fusion_with_token_accounting", fusion_s),
                                   ("total_retrieval", lexical_s + dense_s + fusion_s)):
                timings.append({"population": population, "preset": preset, "stage": stage, "seconds": seconds})

    # Seal candidate IDs and query identities before opening either reference table.
    seal = HERE / "frozen_top100.jsonl.gz"
    with seal.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as handle:
        for (population, preset, k), ranks in compiled.items():
            queries = (plan if population == "validation" else may_plan)[preset][k]
            row = [population, preset, k, [grounded.digest(q) for q in queries], ranks]
            handle.write((json.dumps(row, separators=(",", ":")) + "\n").encode())
    require(seal, frozen_sha := sha(seal))
    truth = truth_for(set(allowed))
    may_truth = {r["reaction_id"]: set(filter(None, r["expected_kegg_ids"].split(";")))
                 for r in csv_rows(case / "reaction_level_results.csv") if r["condition"] == "Baseline" and r["method"] == "rrf"}
    assert set(may_truth) == set(may_base) and sum(map(bool, may_truth.values())) == 15
    old_freeze = read_json(val / "baseline_freeze.json")
    require(val / "_baseline.npz", old_freeze["rankings_sha256"])
    with np.load(val / "_baseline.npz") as stored:
        assert stored["ids"].tolist() == ids
        old_baseline = {f"frozen_{m}": stored[f"frozen_{m}"][:, :100].copy() for m in METHODS}
    baseline_pos = {k: i for i, k in enumerate(map(tuple, old_freeze["keys"]))}
    assert set(baseline_pos) == set(allowed)
    with np.load(val / "rankings.npz") as stored:
        assert stored["ids"].tolist() == ids
        archived = {m: stored[m][:, :100].copy() for m in METHODS}
    with (root / "benchmark/phase3/phase3c_validation/requests.jsonl").open(encoding="utf-8") as handle:
        legacy_requests = {key(r): r["provider_payload_digest"] for r in map(json.loads, handle)}
    assert len(legacy_requests) == 163 and set(legacy_requests) <= set(allowed)
    with (case / "inputs/final_grounded_reaction_evidence.jsonl").open(encoding="utf-8") as handle:
        previous_may = {r["reaction_id"]: grounded.digest(r["provider_payload"]) for r in map(json.loads, handle)}
    assert set(previous_may) == set(may_truth)
    results, may_results, metrics, paired = [], [], [], []
    baselines = {}
    for population, plans, refs in (("validation", plan, truth), ("May-Sershen", may_plan, may_truth)):
        for preset, queries in plans.items():
            cohort = []
            for k, (left, right) in queries.items():
                ranklists = compiled[population, preset, k]
                request, cache_key = request_identity(catalog, ranklists, plans["baseline"][k][0])
                model_id, rid = k if isinstance(k, tuple) else ("May-Sershen", k)
                row = {"population": population, "preset": preset, "model_id": model_id, "reaction_id": rid,
                       "expected": "|".join(sorted(refs[k])), "bm25_query_sha256": grounded.digest(left),
                       "dense_query_sha256": grounded.digest(right), "request_sha256": request, "cache_key": cache_key,
                       "top10": "|".join(ranklists[2][:10])}
                for method, ranked in zip(METHODS, ranklists):
                    row[f"{method}_rank"] = first_rank(ranked, refs[k])
                    if population == "validation":
                        index = indexes[k, NAMES[preset]]
                        historical = [ids[i] for i in archived[method][index[f"{method}_index"]][:100]]
                        row[f"{method}_historical_rank"] = first_rank(historical, refs[k])
                        row[f"{method}_historical_top10_exact"] = historical[:10] == ranked[:10]
                        row[f"{method}_historical_top100_exact"] = historical == ranked
                        if preset == "baseline":
                            old = [ids[i] for i in old_baseline[f"frozen_{method}"][baseline_pos[k]][:100]]
                            row[f"{method}_archived_rank"] = first_rank(old, refs[k])
                            row[f"{method}_archived_top10_exact"] = old[:10] == ranked[:10]
                            row[f"{method}_archived_top100_exact"] = old == ranked
                base = baselines.setdefault((population, k), row.copy())
                row.update(top10_set_changed=set(base["top10"].split("|")) != set(ranklists[2][:10]),
                           top10_order_changed=base["top10"] != row["top10"],
                           request_changed=base["request_sha256"] != request,
                           recovered_top10=not hit(base["rrf_rank"]) and hit(row["rrf_rank"]),
                           lost_top10=hit(base["rrf_rank"]) and not hit(row["rrf_rank"]))
                prior = legacy_requests.get(k) if population == "validation" else previous_may[k]
                row["historical_request_exact"] = request == prior if prior else None
                cohort.append(row)
            (results if population == "validation" else may_results).extend(cohort)
            positives = [r for r in cohort if r["expected"]]
            for method in METHODS:
                ranks = [r[f"{method}_rank"] for r in positives]
                metrics.append({"population": population, "preset": preset, "method": method, "n": len(ranks),
                                **{f"hits_at_{k}": sum(hit(rank, k) for rank in ranks) for k in (1, 3, 5, 10, 20, 50)},
                                "mrr_at_10": sum(1 / rank for rank in ranks if hit(rank)) / len(ranks)})
            paired.append({"population": population, "preset": preset, "n": len(cohort),
                           "historical_requests_compared": sum(r["historical_request_exact"] is not None for r in cohort),
                           "historical_request_exact": sum(r["historical_request_exact"] is True for r in cohort),
                           **{name: sum(r[name] for r in cohort) for name in (
                               "top10_set_changed", "top10_order_changed", "request_changed", "recovered_top10", "lost_top10")}})
    baseline_rows = [r for r in results if r["preset"] == "baseline"]
    save("baseline_verification.json", {
        "n": len(baseline_rows), "query_exact": 969, "baseline_archive_sha256": old_freeze["rankings_sha256"],
        "methods": {m: {
            f"{source}_top{depth}_order_exact": sum(r[f"{m}_{source}_top{depth}_exact"] for r in baseline_rows)
            for source in ("historical", "archived") for depth in (10, 100)
        } | {
            "fresh_top10_hits": sum(hit(r[f"{m}_rank"]) for r in baseline_rows),
            "archived_top10_hits": sum(hit(r[f"{m}_archived_rank"]) for r in baseline_rows),
            "changed_top10_outcomes": [key(r) for r in baseline_rows if hit(r[f"{m}_rank"]) != hit(r[f"{m}_archived_rank"])],
        } for m in METHODS},
    })
    table("metrics.csv", metrics)
    table("paired_comparisons.csv", paired)
    table("reaction_level_results.csv", results)
    table("may_sershen_regression.csv", may_results)
    table("runtime_analysis.csv", timings)
    table("query_length_analysis.csv", lengths)
    save("integration_config.json", {"base_commit": "80a6c1b", "presets": PRESETS, **retrieval.CONFIG,
                                     "device": "cpu", "dtype": "float32", "batch_size": 32, "torch_threads": 8,
                                     "dense_exact_query_reuse": True, "llm_calls": 0})
    save("provenance.json", {"held_out_payload_decoded": False, "network_used": False,
                            "frozen_validation_inputs": freeze["files"], "chemical_resources": chemical_provenance,
                            "catalog_sha256": sha(catalog_path), "encoder_manifest_sha256": retrieval.MANIFEST_SHA256,
                            "encoder_archive_sha256": retrieval.ARCHIVE_SHA256, "document_embeddings_sha256": sha(emb),
                            "may_inputs_sha256": [sha(may_model), sha(case / "inputs/final_species.csv")],
                            "candidate_freeze_sha256": frozen_sha, "elapsed_seconds": perf_counter() - started,
                            "query_mismatches": len(parity), "may_query_mismatches": len(may_parity),
                            "numpy": np.__version__, "python": sys.version,
                            "torch": torch.__version__, "transformers": version("transformers"),
                            "platform": platform.platform(),
                            "processor": os.environ.get("PROCESSOR_IDENTIFIER", platform.processor()),
                            "logical_cores": os.cpu_count(), "document_embedding_bytes": engine.embeddings.nbytes})
    print(pd.DataFrame(paired).to_string(index=False), flush=True)


def request_identity(catalog, ranklists, baseline):
    evidence = retrieval.evidence_for(catalog, *ranklists[:2])
    body = grounded.provider_payload(baseline, evidence)
    return grounded.digest(body), grounded.digest({"schema": "rrf-grounded-request-v1", "provider_payload": body})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reviewed_repository", type=Path)
    main(parser.parse_args().reviewed_repository.resolve())

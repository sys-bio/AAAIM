"""Reproduce P1/Q2 through production serializers and the selected CPU ranker."""
from collections import defaultdict
from pathlib import Path
from time import perf_counter
import argparse
import csv
import gzip
import json
import lzma
import pickle
import platform
import subprocess
import sys

from resources import CACHE, CASE, HERE, WORKTREE, build_matrix, configure, identity, peak_working_set, read, require, retrieval, save

import numpy as np
import pandas as pd

from core.reaction import grounded
from core.reaction.query_enrichment import (DENSE_QUERY_VERSION, LEXICAL_QUERY_VERSION, ECClaim,
    REACTION_ROLES, ReactionContext, chemical_participant, load_chemical_resources)

MAY = "May-Sershen"
METHODS = ("bm25", "dense", "rrf")
EXPECTED = {"implementation_parent": "88cb4a0a674a4a02ad72d810fe53ff5e81dc5fbf",
            "phase3d6": "bdbcacef1eedc3c4ab58169921b2f362a3d2d503",
            "fork_main": "80a6c1bfcd8673caaad8930d9dd5889a2fef96fa",
            "roadmap": "10df2f388c3d7ce674171d00c63eeae0c177cda5",
            "query_research": "b46a0a44c5ac15e231ee4a42a93b44fe0af46de2"}


def get_key(r):
    return r["model_id"], r["reaction_id"]


def sha(path):
    return retrieval.sha256(path)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def jsonl(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def table(name, data, columns=None):
    pd.DataFrame(data, columns=columns).to_csv(HERE / name, index=False, lineterminator="\n")


def git(directory, ref):
    return subprocess.check_output(["git", "rev-parse", ref], cwd=directory, text=True).strip()


def matrix_worker(root):
    if not (CACHE / "production_documents.json").exists():
        build_matrix(root)
    resources, claims = identity(root)
    frozen = read(CACHE / "production_documents.json")
    if claims != frozen["identity"]:
        raise ValueError("Document-matrix identity differs from production CPU settings")
    path = CACHE / "production_documents.npy"
    require(path, frozen["matrix_sha256"])
    worker = object.__new__(retrieval.ReactionRetriever)
    worker.resources = resources
    with lzma.open(resources.catalog_path, "rb") as stream:
        worker.catalog = pickle.load(stream)
    worker.ids = sorted(worker.catalog)
    worker.bm25 = retrieval.BM25([{"kegg_id": kid, "text": retrieval.document_text(kid, worker.catalog[kid])}
                                 for kid in worker.ids])
    worker.model, worker.tokenizer = retrieval.load_encoder(resources.encoder_dir, resources.device)
    worker.embeddings = np.load(path)
    assert worker.embeddings.shape == (12312, 384) and worker.embeddings.dtype == np.float32
    worker.provenance = claims
    return worker, frozen


def projection(root, q0, allowed, hashes):
    projection_start = perf_counter()
    label, mapping, chemistry = load_chemical_resources()
    chemical_seconds = perf_counter() - projection_start
    participants, ecs = defaultdict(list), defaultdict(list)
    phase = root / "benchmark/phase3d"
    p = phase / "metadata_audit/participant_metadata.csv"
    require(p, read(phase / "validation/provenance.json")["audit_projections_sha256"][p.name])
    for r in rows(p):
        if r["split"] != "validation":
            assert r["split"] == "train"
            continue
        k = get_key(r)
        assert k in allowed
        if r["chemical_proxy"] == r["baseline_participant"] == "True" and r["stoichiometry_kind"] != "math":
            ev = {"chebi": r["qualifier_checked_chebi"].split("|") if r["qualifier_checked_chebi"] and r["unsupported"] != "True" else [],
                  "kegg_compound": r["direct_kegg"].split("|") if r["direct_kegg"] else [],
                  "conflicting_identifiers": [], "name": r["baseline_species_name"]}
            participants[k].append(chemical_participant(r["species_id"], r["role"], float(r["stoichiometry_attribute"]),
                                                        r["compartment"], ev, label, mapping))
    p = phase / "validation/ec_provenance_ledger.csv"
    require(p, hashes[p.name])
    for r in rows(p):
        if r["split"] != "validation":
            assert r["split"] == "train"
            continue
        k, source = get_key(r), r["source"]
        assert k in allowed
        ecs[k].append(ECClaim(r["ec"], source, r["associated_id"], r["provenance"], r["ec_resource"],
                              role_label=f"role={REACTION_ROLES.get(source, 'excluded')}",
                              eligible_source=r["eligible_assisted"] == "True", qualifier=r["qualifier"]))
    rebuilt = {k: (q0[k], *ReactionContext(tuple(participants[k]), tuple(ecs[k])).retrieval_queries(q0[k]))
               for k in allowed}
    return rebuilt, chemistry, chemical_seconds, perf_counter() - projection_start


def references(root, allowed):
    from benchmark.scripts.phase3_common import parse_kegg_ids
    import audit

    top = {k[0] for k in allowed}
    output = {}
    for r in audit.mixed_csv(root / "benchmark/data/reactions.csv", top,
                             ["model_id", "reaction_id", "ground_truth_kegg_all"]):
        if get_key(r) in allowed:
            assert get_key(r) not in output
            output[get_key(r)] = set(parse_kegg_ids(r["ground_truth_kegg_all"]))
    assert output.keys() == set(allowed) and all(output.values())
    accepted = {(MAY, r["reaction_id"]): set(filter(None, r["expected_kegg_ids"].split(";")))
                for r in rows(root / CASE / "reaction_level_results.csv") if r["condition"] == "Baseline" and r["method"] == "rrf"}
    assert len(accepted) == 22 and sum(map(bool, accepted.values())) == 15
    return output | accepted


def rank_of(order, wanted):
    return next((i for i, kid in enumerate(order, 1) if kid in wanted), None)


def hit(rank, n=10):
    return rank is not None and rank <= n


def summarize(data, origin, method, population):
    frame = pd.DataFrame([{"model": r["model_id"], "cluster": r["cluster_id"],
        **{f"recall_at_{n}": hit(r[f"{origin}_{method}_rank"], n) for n in (1, 5, 10)},
        "mrr": 1 / r[f"{origin}_{method}_rank"] if r[f"{origin}_{method}_rank"] else 0}
        for r in data])
    fields = ["recall_at_1", "recall_at_5", "recall_at_10", "mrr"]
    return [{"population": population, "origin": origin, "method": method, "aggregation": agg, "n": len(data),
             "mrr_depth": 12312, **scores.to_dict()}
            for agg, scores in (("reaction_micro", frame[fields].mean()),
                                ("model_macro", frame.groupby("model")[fields].mean().mean()),
                                ("cluster_macro", frame.groupby("cluster")[fields].mean().mean()))]


def run(root, research_tree):
    configure()
    for directory, ref, wanted in [(WORKTREE, "HEAD", EXPECTED["implementation_parent"]),
                                   (research_tree, "HEAD", EXPECTED["query_research"])]:
        actual = git(directory, ref)
        if subprocess.run(["git", "merge-base", "--is-ancestor", wanted, actual],
                          cwd=directory, capture_output=True).returncode:
            raise ValueError(f"{wanted} is outside verified ancestry: {directory}")
    research = research_tree / "benchmark/phase3d/query_representation"
    prior = WORKTREE / "benchmark/phase3d/integration"
    ec_dir = WORKTREE / "benchmark/phase3d/ec_eligibility"
    sys.path[:0] = [str(root), str(root / "benchmark/phase3d/metadata_audit")]
    import audit

    val = root / "benchmark/phase3d/validation"
    expected_split = read(val / "provenance.json")["verified_frozen_assets"]["benchmark/phase3/splits.csv"]
    path = root / "benchmark/phase3/splits.csv"
    assert audit.sha(path, True) == expected_split
    allowed = {get_key(r): r["cluster_id"] for r in audit.scope(path) if r["split"] == "validation"}
    assert len(allowed) == 969
    cfg = read(research / "config.json")
    repro = read(research / "provenance.json")
    for name in ("queries.jsonl.gz", "encoder_inputs.jsonl.gz", "representation.py", "truncation_audit.csv"):
        require(research / name, cfg["frozen_inputs"][name])
    for name, expected in repro["frozen_rankings"].items():
        require(research / name, expected)
    expected = {(get_key(r), r["mode"]): r["text"] for r in jsonl(research / "queries.jsonl.gz")
                if r["split"] != "train" and r["mode"] in {"Q0", "Q2"}}
    assert {k for k, _ in expected if k[0] != MAY} == set(allowed)
    ec_state = read(ec_dir / "provenance.json")
    require(ec_dir / "queries.jsonl.gz", repro["phase3d7a_queries_sha256"])
    p1 = {get_key(r): r["bm25"] for r in jsonl(ec_dir / "queries.jsonl.gz") if r["policy"] == "P1"}
    assert p1.keys() == {k for k, _ in expected}
    val_rows, chemistry, chemical_s, project_s = projection(root, {k: expected[k, "Q0"] for k in allowed},
        allowed, read(val / "ranking_freeze.json")["files"])
    assert chemistry == read(prior / "provenance.json")["chemical_resources"]

    start = perf_counter()
    worker, matrix = matrix_worker(root)
    worker_load_s = perf_counter() - start
    # Exercise the real public entry point on native reviewed SBML. Transport
    # is blocked independently of the dry-run setting.
    from core import annotate_model
    case = root / CASE
    old_native = read(prior / "provenance.json")["may_inputs_sha256"]
    model, recommendation = case / "inputs/MaySershenTBME2016_reaction_assessment.xml", case / "inputs/final_species.csv"
    require(model, old_native[0])
    require(recommendation, old_native[1])
    frame = pd.read_csv(recommendation, dtype=str).fillna("")
    frame["annotation"] = frame.reaction_input_annotation.where(frame.reaction_input == "yes", "")
    def forbidden(*_args, **_kwargs):
        raise AssertionError("Provider transport is forbidden during regression")
    start = perf_counter()
    native = annotate_model(str(model), annotate="reactions", reaction_resources=worker.resources,
        species_recommendations_df=frame, reaction_retriever=worker, dry_run=True,
        reaction_transport=forbidden, save_to=str(CACHE / "may_public"))
    native_seconds = perf_counter() - start
    assert native.metrics["provider_attempts"] == 0 and len(native.reaction_evidence) == 22
    native_artifacts = {(MAY, r["reaction_id"]): r for r in native.reaction_evidence}
    for k, r in native_artifacts.items():
        val_rows[k] = r["query"], r["query_enrichment"]["bm25_query"], r["query_enrichment"]["dense_query"]
    assert set(val_rows) == set(p1)
    diagnostics = {get_key(r): r for r in jsonl(research / "encoder_inputs.jsonl.gz")
                   if r["split"] != "train" and r["mode"] == "Q2"}
    assert set(diagnostics) == set(val_rows)
    checks, mismatches = [], []
    ordered = sorted(val_rows)
    start = perf_counter()
    for k in ordered:
        original, lexical, dense = val_rows[k]
        opts = dict(return_offsets_mapping=True, return_special_tokens_mask=True, verbose=False)
        effective = worker.tokenizer(dense, truncation=True, max_length=256, **opts)
        full = worker.tokenizer(dense, truncation=False, verbose=False)["input_ids"]
        frozen = diagnostics[k]
        same_tensor = all(effective[name] == saved for name, saved in frozen["input"].items())
        same_offsets = json.loads(json.dumps(effective["offset_mapping"])) == frozen["offset_mapping"]
        status = {name: result for name, result in frozen["fields"].items() if name.startswith("canonical:")}
        row = {"model_id": k[0], "reaction_id": k[1], "population": MAY if k[0] == MAY else "validation",
               "q0_exact": original == expected[k, "Q0"], "p1_exact": lexical == p1[k],
               "q2_exact": dense == expected[k, "Q2"], "tensor_exact": same_tensor, "offsets_exact": same_offsets,
               "special_tokens_exact": effective["special_tokens_mask"] == frozen["special_tokens_mask"],
               "untruncated_tokens": len(full), "effective_tokens": len(effective["input_ids"]),
               "truncated": len(full) > 256, "canonical_field_denominator": len(status),
               "fully_visible_canonical_entries": sum(s == "full" for s in status.values())}
        checks.append(row)
        if not all(row[f] for f in ("q0_exact", "p1_exact", "q2_exact", "tensor_exact", "offsets_exact", "special_tokens_exact")):
            mismatches.append((k, val_rows[k], [expected[k, "Q0"], p1[k], expected[k, "Q2"]]))
    token_seconds = perf_counter() - start
    table("query_parity.csv", checks)
    save(HERE / "query_discrepancies.json", mismatches)
    if mismatches:
        raise ValueError(f"{len(mismatches)} query/encoder differences; inspect before scoring")
    print("All validation and native May queries and tokenizer outputs match frozen P1/Q2.", flush=True)

    result, timings = rank_new(worker, val_rows, ordered)
    names = {kid: i for i, kid in enumerate(worker.ids)}
    archive = HERE / "production_top100.npz"
    np.savez_compressed(archive, ids=np.asarray(worker.ids), keys=np.asarray(ordered),
        **{m: np.array([[names[id] for id in result[k][m][:100]] for k in ordered], dtype=np.uint16) for m in METHODS})
    save(HERE / "candidate_freeze.json", {"production_top100_sha256": sha(archive),
        "query_parity_sha256": sha(HERE / "query_parity.csv"), "rank_source": "production CPU float32, single query",
        "full_order": "component orders and catalog-ascending fusion tail held in memory before label join"})
    research_ranks = read_research_ranks(research, ec_dir, repro, ec_state, set(ordered), worker.ids)
    old = read_prior_ranks(root, prior, ordered)
    truth = references(root, allowed)
    assert set(truth) == set(ordered)
    per_reaction, compatibility = [], []
    for k in ordered:
        reference = truth[k]
        population = MAY if k[0] == MAY else "validation"
        row = {"model_id": k[0], "reaction_id": k[1], "population": population,
               "cluster_id": allowed.get(k, MAY), "expected": "|".join(sorted(reference)),
               "catalog_positive": any(r in names for r in reference)}
        for m in METHODS:
            r, prior_r = result[k][m], research_ranks[k][m]
            before, after = rank_of(prior_r, reference), rank_of(r, reference)
            row.update({f"research_{m}_rank": before, f"production_{m}_rank": after,
                        f"{m}_top10_exact": r[:10] == prior_r[:10],
                        f"{m}_top100_exact": r[:100] == prior_r[:100],
                        f"{m}_recovered": not hit(before) and hit(after),
                        f"{m}_lost": hit(before) and not hit(after)})
        row["production_rrf_top10"] = "|".join(result[k]["rrf"][:10])
        row["research_rrf_top10"] = "|".join(research_ranks[k]["rrf"][:10])
        actual_evidence = retrieval.evidence_for(worker.catalog, result[k]["bm25"][:100], result[k]["dense"][:100])
        payload = grounded.provider_payload(val_rows[k][0], actual_evidence)
        if k[0] == MAY:
            assert native_artifacts[k]["provider_payload"] == payload
        for comparison, orders in old[k].items():
            previous = retrieval.evidence_for(worker.catalog, orders["bm25"], orders["dense"])
            previous_payload = grounded.provider_payload(val_rows[k][0], previous)
            a, b = ([item["kegg_id"] for item in x] for x in (actual_evidence, previous))
            compatibility.append({"model_id": k[0], "reaction_id": k[1], "population": population,
                "comparison": comparison, "top10_membership_changed": set(a) != set(b), "top10_order_changed": a != b,
                "complete_payload_changed": payload != previous_payload,
                "production_request_sha256": grounded.digest(payload), "comparison_request_sha256": grounded.digest(previous_payload)})
        per_reaction.append(row)
    table("validation_regressions.csv", [r for r in per_reaction if r["population"] == "validation"])
    table("may_sershen_regressions.csv", [r for r in per_reaction if r["population"] == MAY])
    for pop, file in (("validation", "validation_metrics.csv"), (MAY, "may_sershen_metrics.csv")):
        positive = [r for r in per_reaction if r["population"] == pop and r["expected"]]
        table(file, [row for origin in ("production", "research") for m in METHODS for row in summarize(positive, origin, m, pop)])
    table("request_compatibility.csv", compatibility)
    frame = pd.DataFrame(compatibility)
    save(HERE / "cache_counts.json", frame.groupby(["population", "comparison"])[
        ["top10_membership_changed", "top10_order_changed", "complete_payload_changed"]].sum().reset_index().to_dict("records"))
    cfg = {"bm25_query_version": LEXICAL_QUERY_VERSION, "dense_query_version": DENSE_QUERY_VERSION,
           "ec_policy": "P1", "dense_representation": "Q2", **retrieval.CONFIG}
    save(HERE / "selected_method.json", cfg)
    save(HERE / "resource_manifest.json", {**matrix, "chemical_resources": chemistry, "archive_relative_path": "benchmark/dist/aaaim-phase3b-selected-epoch1-inference.zip",
         "matrix": "_cache/production_documents.npy"})
    save(HERE / "runtime.json", {"chemical_load_s": chemical_s, "projection_and_construction_s": project_s,
        "worker_verified_matrix_load_s": worker_load_s, "may_public_dry_run_s": native_seconds,
        "tokenization_parity_s": token_seconds, **timings, "replay_peak_working_set": peak_working_set()})
    save(HERE / "provenance.json", {"sources": EXPECTED, "ec_source": "Phase 3D.7a at implementation parent 88cb4a0",
        "research_query_sha256": sha(research / "queries.jsonl.gz"), "production_candidate_sha256": sha(archive),
        "selected_method_sha256": sha(HERE / "selected_method.json"), "resource_manifest_sha256": sha(HERE / "resource_manifest.json"),
        "platform": platform.platform(), "python": sys.version, "validation_n": len(allowed),
        "catalog_positive_validation_n": sum(r["catalog_positive"] for r in per_reaction if r["population"] == "validation"),
        "may_positives": 15, "may_no_match": 7, "held_out_payload_decoded": False, "provider_attempts": 0})
    print("Production validation and May regression artifacts written.", flush=True)


def rank_new(worker, queries, ordered):
    found = {}
    times = dict(bm25_seconds=0.0, dense_encode_seconds=0.0, dense_scoring_seconds=0.0, fusion_seconds=0.0)
    start_all = perf_counter()
    for at, k in enumerate(ordered, 1):
        _, bm_text, dense_text = queries[k]
        t = perf_counter()
        bm = worker.bm25.rank(bm_text, len(worker.ids))
        times["bm25_seconds"] += perf_counter() - t
        t = perf_counter()
        vect = worker.encode([dense_text])[0]
        times["dense_encode_seconds"] += perf_counter() - t
        t = perf_counter()
        dense = worker.dense_ranking(vect, len(worker.ids))
        times["dense_scoring_seconds"] += perf_counter() - t
        t = perf_counter()
        fused = retrieval.fusion([bm[:100], dense[:100]], worker.ids)
        times["fusion_seconds"] += perf_counter() - t
        # Keep full orders for MRR without retaining repeated catalog strings.
        found[k] = {"bm25": bm, "dense": dense, "rrf": fused}
        if at % 250 == 0:
            print(f"Ranked {at}/{len(ordered)} production query pairs.", flush=True)
    return found, {**times, "full_catalog_ranking_seconds": perf_counter() - start_all}


def read_research_ranks(research, ec_dir, repro, ec_state, allowed, ids):
    require(ec_dir / "component_rankings.npz", repro["phase3d7a_ranking_sha256"])
    require(ec_dir / "ranking_index.jsonl.gz", ec_state["frozen_files"]["ranking_index.jsonl.gz"])
    with np.load(ec_dir / "component_rankings.npz") as lexical, np.load(research / "dense_rankings.npz") as dense:
        assert lexical["ids"].tolist() == dense["ids"].tolist() == ids
        bm_orders, dense_orders = lexical["bm25"], dense["dense"]
    output = {}
    for r in jsonl(research / "ranking_index.jsonl.gz"):
        if r["mode"] == "Q2" and r["lexical_policy"] == "P1":
            bm, dense = ([ids[i] for i in vec] for vec in (bm_orders[r["lexical_index"]], dense_orders[r["dense_index"]]))
            output[get_key(r)] = {"bm25": bm, "dense": dense, "rrf": retrieval.fusion([bm[:100], dense[:100]], ids)}
    assert output.keys() == allowed
    return output


def read_prior_ranks(root, prior, ordered):
    archive = prior / "frozen_top100.jsonl.gz"
    require(archive, read(prior / "provenance.json")["candidate_freeze_sha256"])
    catalog = defaultdict(dict)
    for _, preset, k, _, orders in jsonl(archive):
        if preset in {"baseline", "hybrid-bc-a"}:
            k = tuple(k) if isinstance(k, list) else (MAY, k)
            catalog[k]["Phase3D6_" + preset] = {"bm25": orders[0], "dense": orders[1]}
    old_paths = {"bm25": "benchmark/phase3/retrieval_baselines/rankings_bm25.jsonl",
                 "dense": "benchmark/phase3/phase3b_full/rankings_epoch_1.jsonl"}
    verified = read(root / "benchmark/phase3d/validation/provenance.json")["verified_frozen_assets"]
    components = {}
    for method, name in old_paths.items():
        path = root / name
        require(path, verified[name])
        components[method] = {get_key(r): r["ranked_ids"] for r in jsonl(path)}
        assert components[method].keys() == {k for k in ordered if k[0] != MAY}
    for k in ordered:
        if k[0] != MAY:
            catalog[k]["historical_Phase3B"] = {method: vals[k] for method, vals in components.items()}
    return catalog


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("reviewed_checkout", type=Path)
    cli.add_argument("research_worktree", type=Path)
    args = cli.parse_args()
    run(args.reviewed_checkout.resolve(), args.research_worktree.resolve())

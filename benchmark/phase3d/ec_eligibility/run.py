"""Run audit, rank, and evaluate as separate steps using the reviewed checkout."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
from importlib.metadata import version
import json
import lzma
import os
from pathlib import Path
import pickle
import sys
from time import perf_counter
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
WORKTREE = HERE.parents[2]
sys.path.insert(0, str(WORKTREE))
sys.path.append(str(Path(sys.base_prefix) / "Lib/site-packages"))
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")

import libsbml
import numpy as np
import pandas as pd

from core.reaction import retrieval as engine
from core.reaction.grounded import digest
from core.reaction.query_enrichment import ECClaim, REACTION_ROLES, ReactionContext
from core.reaction.species_evidence import build_queries
from eligibility import POLICIES, inventory_rows, minimal_claims, native_claims, q_claims, raw_cv

METHODS = ("bm25", "dense", "rrf")
MAY = "May-Sershen"
sha = engine.sha256


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def jsrows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        yield from map(json.loads, handle)


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def table(name, obj):
    pd.DataFrame(obj).to_csv(HERE / name, index=False, lineterminator="\n")


def dump(path, obj):
    with path.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as out:
        for item in obj:
            out.write((json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n").encode())


def check(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Frozen input changed: {path}")


def key(row):
    return row["model_id"], row["reaction_id"]


class Inputs:
    def __init__(self, root):
        self.root = root
        self.audit = root / "benchmark/phase3d/metadata_audit"
        self.val = root / "benchmark/phase3d/validation"
        self.case = root / "benchmark/case_studies/may_sershen_retrieval_ablation"
        self.previous = HERE.parent / "integration"
        # Load the prior allowlist helper, with no label import.
        sys.path.extend([str(root), str(self.audit)])
        import audit

        self.audit_metadata = read(self.audit / "benchmark_provenance.json")
        split = root / "benchmark/phase3/splits.csv"
        assert audit.sha(split, True) == self.audit_metadata["verified"]["benchmark/phase3/splits.csv"]
        self.allowed = {key(r): r for r in audit.scope(split)}
        self.val_keys = {k for k, r in self.allowed.items() if r["split"] == "validation"}
        assert len(self.allowed) == 4466 and len(self.val_keys) == 969
        self.val_freeze = read(self.val / "ranking_freeze.json")
        self.may_prov = read(self.case / "provenance.json")
        self.previous_prov = read(self.previous / "provenance.json")


def audit_queries(inputs):
    t = perf_counter()
    check(inputs.val / "ec_provenance_ledger.csv", inputs.val_freeze["files"]["ec_provenance_ledger.csv"])
    check(inputs.val / "queries.jsonl.gz", inputs.val_freeze["files"]["queries.jsonl.gz"])
    verified_models, by_model, ledger, native, projection = {}, defaultdict(set), defaultdict(list), {}, {}
    for k in inputs.allowed:
        by_model[k[0]].add(k[1])
    for row in rows(inputs.val / "ec_provenance_ledger.csv"):
        k = key(row)
        assert k in inputs.allowed and row["split"] == inputs.allowed[k]["split"]
        ledger[k].append(row)
    inventory = []
    for mid, rids in sorted(by_model.items()):
        rel = f"benchmark/models/{mid}.xml"
        path = inputs.root / rel
        expected = inputs.audit_metadata["verified"][rel]
        assert not path.is_symlink()
        check(path, expected)
        verified_models[mid] = expected
        document = libsbml.readSBMLFromFile(str(path))
        model = document.getModel()
        assert model is not None
        xml_entities = {element.get("id"): element for element in ET.parse(path).iter()
                        if element.tag.rsplit("}", 1)[-1] in {"reaction", "species"}}
        for rid in sorted(rids):
            k = mid, rid
            reaction = model.getReaction(rid)
            assert reaction is not None, k
            meta = inputs.allowed[k]
            native[k] = tuple(native_claims(model, reaction))
            raw = defaultdict(list)
            for ec, uri, family, label in raw_cv(xml_entities[rid]):
                raw[ec, uri].append((family, label))
            claims = []
            for row in ledger[k]:
                source = row["source"]
                legacy = row["qualifier"]
                observed = raw.get((row["ec"], row["ec_resource"]), [])
                family, qualifier = next((item for item in observed if item == ("biological", legacy)),
                                         observed[0] if len(observed) == 1 else
                                         ("biological" if legacy else "unknown", legacy))
                if not source.endswith("_cvterm"):
                    family = "not_applicable"
                claim = ECClaim(row["ec"], source, row["associated_id"] or rid, row["provenance"],
                                row["ec_resource"], role_label=f"role={REACTION_ROLES.get(source, 'excluded')}",
                                eligible_source=row["eligible_assisted"] == "True", qualifier=qualifier)
                claims.append((claim, family))
            extra = tuple(minimal_claims(model, reaction, xml_entities, claims))
            projection[k] = (*claims, *extra)
            for item, prior in zip(inventory_rows(k, meta["split"], meta["cluster_id"], "frozen_projection", claims, True),
                                   ledger[k], strict=True):
                inventory.append({**item, "historical_qualifier": prior["qualifier"]})
            inventory.extend(item for item in inventory_rows(k, meta["split"], meta["cluster_id"],
                             "P4_scope_extension", projection[k], True) if item["source"].startswith("local_"))
            inventory.extend(inventory_rows(k, meta["split"], meta["cluster_id"], "native_SBML", native[k], False))
            # Preserve raw-only EC links skipped by native libSBML CV parsing.
            native_resources = {(c.ec, c.raw) for c, _ in native[k] if c.source == "reaction_cvterm"}
            raw_only = [(ECClaim(ec, "reaction_cvterm", rid, "uncertain_provenance", uri,
                                 eligible_source=False, qualifier=label), family)
                        for (ec, uri), qualifiers in raw.items() if (ec, uri) not in native_resources
                        for family, label in qualifiers]
            inventory.extend(inventory_rows(k, meta["split"], meta["cluster_id"], "raw_SBML_unparsed", raw_only, False))
            for mod in reaction.getListOfModifiers():
                sid = mod.getSpecies()
                native_uris = {(c.ec, c.raw) for c, _ in native[k]
                               if c.source == "modifier_cvterm" and c.associated_id == sid}
                unparsed = [(ECClaim(ec, "modifier_cvterm", sid, "uncertain_provenance", uri,
                                    entity=sid, role_label="modifier", eligible_source=False, qualifier=label), family)
                            for ec, uri, family, label in raw_cv(xml_entities[sid]) if (ec, uri) not in native_uris]
                inventory.extend(inventory_rows(k, meta["split"], meta["cluster_id"], "raw_SBML_unparsed", unparsed, False))

    for asset in inputs.may_prov["assets"]:
        if asset["path"].endswith(("final_species.csv", "MaySershenTBME2016_reaction_assessment.xml")):
            check(inputs.root / asset["path"], asset["sha256"])
    may_model = inputs.case / "inputs/MaySershenTBME2016_reaction_assessment.xml"
    frame = pd.read_csv(inputs.case / "inputs/final_species.csv", dtype=str).fillna("")
    frame["annotation"] = frame.reaction_input_annotation.where(frame.reaction_input == "yes", "")
    may0 = {r["reaction_id"]: r for r in build_queries(may_model, frame, enrichment="hybrid-b-a")}
    may1 = {r["reaction_id"]: r for r in build_queries(may_model, frame, enrichment="hybrid-bc-a")}
    document = libsbml.readSBMLFromFile(str(may_model))
    model = document.getModel()
    xml_entities = {element.get("id"): element for element in ET.parse(may_model).iter()
                    if element.tag.rsplit("}", 1)[-1] in {"reaction", "species"}}
    for rid in may0:
        reaction = model.getReaction(rid)
        claims = tuple(native_claims(model, reaction))
        extra = tuple(minimal_claims(model, reaction, xml_entities, claims))
        projection[MAY, rid] = (*claims, *extra)
        for item in inventory_rows((MAY, rid), MAY, MAY, "native_SBML", projection[MAY, rid], True):
            if item["source"].startswith("local_"):
                item["origin"] = "P4_scope_extension"
            inventory.append(item)
    assert len(may0) == len(may1) == 22
    historical = {(key(r), r["fields"]): r["query"] for r in jsrows(inputs.val / "queries.jsonl.gz")}
    assert {k for k, _ in historical} == inputs.val_keys
    serialized = []
    timing = {}
    for policy in POLICIES:
        started = perf_counter()
        for k in sorted(inputs.val_keys | {(MAY, rid) for rid in may0}):
            if k[0] == MAY:
                base = may0[k[1]]["query_enrichment"]["bm25_query"]
                dense = may0[k[1]]["query_enrichment"]["dense_query"]
                expected = may1[k[1]]["query_enrichment"]["bm25_query"]
                split, cluster = MAY, MAY
            else:
                base, dense, expected = (historical[k, field] for field in ("B", "A", "BC"))
                split, cluster = "validation", inputs.allowed[k]["cluster_id"]
            claims = q_claims(projection[k], policy)
            suffix = ReactionContext(ec_claims=claims).suffixes().get("C")
            bm25 = base + "\n" + suffix if suffix else base
            if policy == "P1":
                assert bm25 == expected, k
            serialized.append({"model_id": k[0], "reaction_id": k[1], "split": split, "cluster_id": cluster,
                               "policy": policy, "bm25": bm25, "dense": dense,
                               "bm25_sha256": digest(bm25), "dense_sha256": digest(dense),
                               "eligible_ecs": sorted({c.ec for c in claims if c.eligible}),
                               "eligible_claims": sum(c.eligible for c in claims)})
        timing[policy] = perf_counter() - started
    table("ec_claim_inventory.csv", inventory)
    coverage(inventory)
    dump(HERE / "queries.jsonl.gz", serialized)
    config = {"policies": POLICIES, "source_rules_sha256": sha(HERE / "eligibility.py"),
              "policy_rationale_sha256": sha(HERE / "eligibility_policy.md"),
              "queries_sha256": sha(HERE / "queries.jsonl.gz"), "inventory_sha256": sha(HERE / "ec_claim_inventory.csv"),
              "validation_ledger_sha256": inputs.val_freeze["files"]["ec_provenance_ledger.csv"],
              "prior_query_archive_sha256": inputs.val_freeze["files"]["queries.jsonl.gz"],
              "pinned_models": verified_models, "retrieval": engine.CONFIG, "device": "cpu", "dtype": "float32",
              "batch_size": 32, "bootstrap_seed": 37, "bootstrap_draws": 10000,
              "scope": {"train": 3497, "validation": 969, MAY: 22}, "held_out_payload_decoded": False,
              "network_used_for_inference": False, "live_llm_calls": 0}
    save(HERE / "config.json", config)
    save(HERE / "audit_timing.json", {"audit_seconds": perf_counter() - t, "serialization_seconds": timing})
    print(f"Metadata, eligibility rules and {len(serialized):,} query pairs frozen. P1 query parity exact.", flush=True)


def coverage(inventory):
    counts = []
    groups = defaultdict(list)
    for row in inventory:
        for scope, label in (("all", "all"), ("model", row["model_id"]), ("cluster", row["cluster_id"])):
            groups[row["split"], row["origin"], scope, label].append(row)
    for (split, origin, scope, label), cohort in groups.items():
        key_of = key
        qd = defaultdict(set)
        for r in cohort:
            if r["qualifier_family"] != "not_applicable":
                qd[key_of(r)].add((r["qualifier_family"], r["qualifier"]))
        summary = {"multiple_qualifier_reactions": sum(len(v) > 1 for v in qd.values()),
                   "duplicate_ec_reactions": len({key_of(r) for r in cohort if r["duplicate_ec_evidence"]}),
                   "independent_source_reactions": len({key_of(r) for r in cohort if r["same_ec_other_source"]})}
        for source, family, qualifier in sorted({(r["source"], r["qualifier_family"], r["qualifier"]) for r in cohort}):
            subgroup = [r for r in cohort if (r["source"], r["qualifier_family"], r["qualifier"]) == (source, family, qualifier)]
            cohort1 = {key_of(r) for r in cohort if r["P1"]}
            counts.append({"split": split, "origin": origin, "scope": scope, "group": label, **summary,
                           "source": source, "qualifier_family": family, "qualifier": qualifier,
                           "claims": len(subgroup), "reactions": len({key_of(r) for r in subgroup}),
                           "would_lose_all_without_qualifier": len(cohort1 - {key_of(r) for r in cohort if r["P1"]
                               and (r["qualifier_family"], r["qualifier"]) != (family, qualifier)}),
                           **{f"{p}_claims": sum(r[p] for r in subgroup) for p in POLICIES}})
    table("qualifier_coverage_summary.csv", counts)


def gate():
    cfg = read(HERE / "config.json")
    assert cfg["policies"] == POLICIES
    for name, field in (("queries.jsonl.gz", "queries_sha256"), ("ec_claim_inventory.csv", "inventory_sha256"),
                        ("eligibility.py", "source_rules_sha256"), ("eligibility_policy.md", "policy_rationale_sha256")):
        check(HERE / name, cfg[field])
    return cfg


def rank(inputs):
    import torch
    from threadpoolctl import threadpool_limits

    cfg = gate()
    cfg_hash = sha(HERE / "config.json")
    started = perf_counter()
    torch.set_num_threads(8)
    threadpool_limits(limits=4, user_api="blas")
    qrows = list(jsrows(HERE / "queries.jsonl.gz"))
    assert {key(r) for r in qrows if r["split"] == "validation"} == inputs.val_keys
    prior_file = inputs.previous / "frozen_top100.jsonl.gz"
    check(prior_file, inputs.previous_prov["candidate_freeze_sha256"])
    old = {(preset, tuple(k) if isinstance(k, list) else (MAY, k)): (hashes, ranks)
           for _, preset, k, hashes, ranks in jsrows(prior_file) if preset in {"hybrid-b-a", "hybrid-bc-a"}}
    catalog = WORKTREE / "data/kegg/kegg_reaction_features.lzma"
    check(catalog, engine.CATALOG_SHA256)
    with lzma.open(catalog, "rb") as handle:
        entries = pickle.load(handle)
    ids = sorted(entries)
    pos = {kid: i for i, kid in enumerate(ids)}
    encdir = inputs.case / "_cache/encoder"
    engine.verify_model_dir(encdir)
    emb = next(f for f in (inputs.case / "_cache").glob("documents_*.npy")
               if sha(f) == inputs.previous_prov["document_embeddings_sha256"])
    retriever = object.__new__(engine.ReactionRetriever)
    retriever.resources = engine.RetrievalResources(str(catalog), str(encdir), batch_size=32)
    retriever.embeddings = np.load(emb)
    assert retriever.embeddings.shape == (12312, 384) and retriever.embeddings.dtype == np.float32
    retriever.model, retriever.tokenizer = engine.load_encoder(str(encdir), "cpu")
    bm = engine.BM25([{"kegg_id": k, "text": engine.document_text(k, entries[k])} for k in ids])
    startup_s = perf_counter() - started
    bm_q = list(dict.fromkeys(r["bm25"] for r in qrows))
    dense_q = list(dict.fromkeys(r["dense"] for r in qrows))
    indexes = [{q: i for i, q in enumerate(qs)} for qs in (bm_q, dense_q)]
    ranked_bm, ranked_dense = [], []
    bm_times, dense_times = {}, {}
    prior_extension = HERE / "initial_ranking_freeze.json"
    reused_bm = reused_dense = 0
    if prior_extension.exists() and (HERE / "provenance.json").exists():
        prior_frozen = read(prior_extension)
        stored = read(HERE / "provenance.json")
        if stored["frozen_files"] == prior_frozen["frozen_files"]:
            initial_rows = [r for r in qrows if r["policy"] != "P4"]
            initial_text = "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in initial_rows)
            assert hashlib.sha256(initial_text.encode()).hexdigest() == prior_frozen["initial_query_rows_sha256"]
            for name, checksum in stored["frozen_files"].items():
                check(HERE / name, checksum)
            for field, value in (("catalog_sha256", sha(catalog)), ("encoder_manifest_sha256", engine.MANIFEST_SHA256),
                                 ("document_embeddings_sha256", sha(emb))):
                assert stored[field] == value
            previous_idx = list(jsrows(HERE / "ranking_index.jsonl.gz"))
            for r, prior in zip(initial_rows, previous_idx, strict=True):
                assert key(r) == key(prior) and r["policy"] == prior["policy"]
                bm_times[r["bm25"]] = prior["bm25_seconds"]
                dense_times[r["dense"]] = prior["dense_seconds"]
            with np.load(HERE / "component_rankings.npz") as archive:
                assert archive["ids"].tolist() == ids
                ranked_bm, ranked_dense = list(archive["bm25"]), list(archive["dense"])
            reused_bm, reused_dense = len(ranked_bm), len(ranked_dense)
    print(f"Ranking {len(bm_q)} unique lexical queries and {len(dense_q)} unique dense queries.", flush=True)
    for q in bm_q[reused_bm:]:
        tick = perf_counter()
        ranked_bm.append([pos[k] for k in bm.rank(q, len(ids))])
        bm_times[q] = perf_counter() - tick
    for start in range(reused_dense, len(dense_q), 32):
        batch = dense_q[start:start + 32]
        tick = perf_counter()
        vectors = retriever.encode(batch)
        batch_time = (perf_counter() - tick) / len(batch)
        for q, vector in zip(batch, vectors):
            tick = perf_counter()
            scores = retriever.embeddings @ vector
            ranked_dense.append(np.argsort(-scores, kind="stable"))
            dense_times[q] = (perf_counter() - tick) + batch_time
    bm_array = np.asarray(ranked_bm, dtype="uint16")
    dense_array = np.asarray(ranked_dense, dtype="uint16")
    dense_lengths = {q: len(tokens) for q, tokens in zip(dense_q, retriever.tokenizer(
        dense_q, truncation=False, verbose=False)["input_ids"])}
    differences, fused_cache, ranking_rows = Counter(), {}, []
    for r in qrows:
        indexes_pair = indexes[0][r["bm25"]], indexes[1][r["dense"]]
        b, d = (bm_array[indexes_pair[0]], dense_array[indexes_pair[1]])
        if indexes_pair not in fused_cache:
            tick = perf_counter()
            order = engine.fusion([[ids[j] for j in v[:100]] for v in (b, d)], ids)
            fused_cache[indexes_pair] = ([pos[x] for x in order], perf_counter() - tick)
        fused, fusion_time = fused_cache[indexes_pair]
        if r["policy"] in {"P0", "P1"}:
            prior = "hybrid-b-a" if r["policy"] == "P0" else "hybrid-bc-a"
            hashes, ranking = old[prior, key(r)]
            assert [r["bm25_sha256"], r["dense_sha256"]] == hashes
            for method, prev, new in zip(METHODS, ranking, (b, d, fused)):
                for depth in (10, 100):
                    if prev[:depth] != [ids[i] for i in new[:depth]]:
                        differences[r["split"], r["policy"], method, depth] += 1
        ranking_rows.append({**{f: r[f] for f in ("model_id", "reaction_id", "split", "cluster_id", "policy",
                                                  "eligible_ecs", "eligible_claims")},
                             "bm25_index": indexes_pair[0], "dense_index": indexes_pair[1],
                             "bm25_tokens": len(engine.tokenise(r["bm25"])), "dense_tokens": dense_lengths[r["dense"]],
                             "bm25_seconds": bm_times[r["bm25"]], "dense_seconds": dense_times[r["dense"]],
                             "fusion_seconds": fusion_time})
    dump(HERE / "ranking_index.jsonl.gz", ranking_rows)
    np.savez_compressed(HERE / "component_rankings.npz", ids=np.asarray(ids), bm25=bm_array, dense=dense_array)
    check(HERE / "config.json", cfg_hash)
    provenance = {"configuration_sha256": cfg_hash, "policy_freeze": cfg["queries_sha256"],
                  "prior_candidate_sha256": sha(prior_file), "catalog_sha256": sha(catalog),
                  "encoder_manifest_sha256": engine.MANIFEST_SHA256, "encoder_archive_sha256": engine.ARCHIVE_SHA256,
                  "document_embeddings_sha256": sha(emb), "python": sys.version, "numpy": np.__version__,
                  "torch": torch.__version__, "transformers": version("transformers"), "cpu": os.environ.get("PROCESSOR_IDENTIFIER"),
                  "held_out_payload_decoded": False, "live_llm_calls": 0,
                  "startup_seconds": startup_s, "total_seconds": perf_counter() - started,
                  "unique_BM25_queries": len(bm_q), "unique_dense_queries": len(dense_q),
                  "unique_fused_pairs": len(fused_cache),
                  "pre_extension_BM25_rankings_reused": reused_bm, "pre_extension_dense_rankings_reused": reused_dense,
                  "phase3d6_top_order_differences": [[*k, v] for k, v in sorted(differences.items())],
                  "frozen_files": {name: sha(HERE / name) for name in ("ranking_index.jsonl.gz", "component_rankings.npz")},
                  "rrf_replay": "Apply production fusion to frozen component top 100; catalog-ordered zero-score tail."}
    save(HERE / "provenance.json", provenance)
    print("Component rankings frozen before reference join.", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("audit", "rank"))
    ap.add_argument("reviewed_checkout", type=Path)
    args = ap.parse_args()
    funcs = {"audit": audit_queries, "rank": rank}
    funcs[args.stage](Inputs(args.reviewed_checkout.resolve()))

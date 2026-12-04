"""Verify the frozen ranking archive before opening permitted reference labels."""
import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from run import (HERE, MAY, METHODS, POLICIES, Inputs, check, engine, gate, jsrows, key, read, rows, sha, table)

KS = (1, 5, 10, 20, 50)


def references(inputs):
    import audit
    from benchmark.scripts.phase3_common import parse_kegg_ids

    allowed_models = {k[0] for k in inputs.val_keys}
    val = {}
    for r in audit.mixed_csv(inputs.root / "benchmark/data/reactions.csv", allowed_models,
                             ["model_id", "reaction_id", "ground_truth_kegg_all"]):
        k = key(r)
        if k in inputs.val_keys:
            assert k not in val
            val[k] = set(parse_kegg_ids(r["ground_truth_kegg_all"]))
    assert val.keys() == inputs.val_keys and all(val.values())
    may = {(MAY, r["reaction_id"]): set(filter(None, r["expected_kegg_ids"].split(";")))
           for r in rows(inputs.case / "reaction_level_results.csv") if r["condition"] == "Baseline" and r["method"] == "rrf"}
    assert len(may) == 22 and sum(map(bool, may.values())) == 15
    return val | may


def score_lists(inputs):
    cfg = gate()
    pro = read(HERE / "provenance.json")
    check(HERE / "config.json", pro["configuration_sha256"])
    for name, checksum in pro["frozen_files"].items():
        check(HERE / name, checksum)
    ranking_index = list(jsrows(HERE / "ranking_index.jsonl.gz"))
    assert {key(r) for r in ranking_index if r["split"] == "validation"} == inputs.val_keys
    assert len(ranking_index) == 991 * len(POLICIES)
    with np.load(HERE / "component_rankings.npz") as archive:
        ids, lexical, dense = archive["ids"].tolist(), archive["bm25"], archive["dense"]
    assert lexical.shape[1] == dense.shape[1] == len(ids) == 12312
    pos = {kid: i for i, kid in enumerate(ids)}
    inverse_cache, fused_cache = {}, {}
    effective_pairs = {(r["bm25_index"], r["dense_index"]) for r in ranking_index}
    for pair in effective_pairs:
        b, d = lexical[pair[0]], dense[pair[1]]
        fused_cache[pair] = np.asarray([pos[x] for x in engine.fusion(
            [[ids[j] for j in v[:100]] for v in (b, d)], ids)], dtype=np.uint16)
    # All component and fused orders are now fixed. Only these permitted references are opened.
    truth = references(inputs)
    scores, no_matches = {}, []
    for r in ranking_index:
        k, policy = key(r), r["policy"]
        target_ids = [pos[x] for x in truth[k] if x in pos]
        b, d = r["bm25_index"], r["dense_index"]
        rankings = lexical[b], dense[d], fused_cache[b, d]
        packet = {**r, "expected": "|".join(sorted(truth[k]))}
        for method, ix, ranked in zip(METHODS, (b, d, (b, d)), rankings):
            lookup = method, ix
            if lookup not in inverse_cache:
                inverse = np.empty(len(ids), dtype=np.uint16)
                inverse[ranked] = np.arange(1, len(ids) + 1, dtype=np.uint16)
                inverse_cache[lookup] = inverse
            packet[f"{method}_rank"] = int(inverse_cache[lookup][target_ids].min()) if target_ids else None
            packet[f"{method}_top10"] = "|".join(ids[j] for j in ranked[:10])
        scores[k, policy] = packet
        if not truth[k]:
            no_matches.append({name: packet[name] for name in ("model_id", "reaction_id", "policy", "rrf_top10", "eligible_ecs")})
    table("may_no_match_candidates.csv", no_matches)
    validate_prior(inputs, scores)
    return cfg, truth, scores


def validate_prior(inputs, scores):
    results = []
    for filename in ("reaction_level_results.csv", "may_sershen_regression.csv"):
        for r in rows(inputs.previous / filename):
            mode = {"hybrid-b-a": "P0", "hybrid-bc-a": "P1"}.get(r["preset"])
            if not mode:
                continue
            k = key(r)
            s = scores[k, mode]
            for method in METHODS:
                current = s[f"{method}_rank"]
                field = "biencoder" if method == "dense" else method
                earlier = r[f"{field}_rank"]
                if hit(current, 10) != hit(float(earlier) if earlier else None, 10):
                    results.append({"model_id": k[0], "reaction_id": k[1], "policy": mode, "method": method,
                                    "old_rank": earlier, "new_rank": current})
    table("phase3d6_outcome_differences.csv", pd.DataFrame(results, columns=[
        "model_id", "reaction_id", "policy", "method", "old_rank", "new_rank"]))


def hit(rank, cutoff):
    return rank is not None and rank <= cutoff


def metrics(keys, cohort, scores, population, policies=POLICIES):
    output = []
    for p in policies:
        data = [scores[k, p] for k in keys]
        for method in METHODS:
            vals = pd.DataFrame([{
                "model": r["model_id"], "cluster": r["cluster_id"],
                **{f"recall_at_{x}": hit(r[f"{method}_rank"], x) for x in KS},
                "mrr": 1 / r[f"{method}_rank"] if r[f"{method}_rank"] else 0,
            } for r in data])
            columns = [f"recall_at_{x}" for x in KS] + ["mrr"]
            for measure, means in (
                ("reaction_micro", vals[columns].mean()),
                ("model_macro", vals.groupby("model")[columns].mean().mean()),
                ("cluster_macro", vals.groupby("cluster")[columns].mean().mean()),
            ):
                output.append({"population": population, "cohort": cohort, "policy": p,
                               "method": method, "aggregation": measure, "n": len(data),
                               "models": vals.model.nunique(), "clusters": vals.cluster.nunique(),
                               "small_stratum": len(data) < 10 or vals.cluster.nunique() < 2, **means.to_dict()})
    return output


def paired(keys, cohort, scores, population, cfg):
    output = []
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    clusters, inverse = np.unique([scores[k, "P0"]["cluster_id"] for k in keys], return_inverse=True)
    models, model_index = np.unique([k[0] for k in keys], return_inverse=True)
    draw = (rng.integers(0, len(clusters), size=(cfg["bootstrap_draws"], len(clusters)))
            if len(clusters) > 1 else None)
    for a, b in (("P0", "P1"), ("P0", "P2"), ("P0", "P3"), ("P0", "P4"),
                 ("P1", "P2"), ("P1", "P3"), ("P1", "P4"), ("P2", "P3")):
        earlier, later = (pd.DataFrame([scores[k, p] for k in keys]) for p in (a, b))
        for method in METHODS:
            early = earlier[f"{method}_rank"].le(10).fillna(False).to_numpy()
            late = later[f"{method}_rank"].le(10).fillna(False).to_numpy()
            delta = late.astype(int) - early.astype(int)
            size = np.bincount(inverse)
            signed = np.bincount(inverse, weights=delta)
            by_cluster = signed / size
            by_model = np.bincount(model_index, weights=delta)
            micro_ci = np.quantile(signed[draw].sum(1) / size[draw].sum(1), [.025, .975]) if draw is not None else (None, None)
            macro_ci = np.quantile(by_cluster[draw].mean(1), [.025, .975]) if draw is not None else (None, None)
            output.append({"population": population, "cohort": cohort, "base": a, "policy": b, "method": method,
                           "n": len(keys), "clusters": len(clusters),
                           "top10_recovered": int((delta == 1).sum()), "top10_lost": int((delta == -1).sum()),
                           "delta_micro": delta.mean(), "cluster_bootstrap_micro_low": micro_ci[0],
                           "cluster_bootstrap_micro_high": micro_ci[1], "delta_cluster_macro": by_cluster.mean(),
                           "cluster_bootstrap_macro_low": macro_ci[0], "cluster_bootstrap_macro_high": macro_ci[1],
                           "clusters_better": int((signed > 0).sum()), "clusters_worse": int((signed < 0).sum()),
                           "clusters_unchanged": int((signed == 0).sum()),
                           "models_better": int((by_model > 0).sum()), "models_worse": int((by_model < 0).sum()),
                           "models_unchanged": len(models) - int((by_model != 0).sum()),
                           "top10_order_changed": int(earlier[f"{method}_top10"].ne(later[f"{method}_top10"]).sum()),
                           "bm25_query_changes": int(earlier.bm25_index.ne(later.bm25_index).sum())})
    return output


def analysis_rows(scored, truth, claims):
    output = []
    for (k, policy), new in scored.items():
        if policy not in {"P2", "P3", "P4"} or not truth[k]:
            continue
        old = scored[k, "P1"]
        if all(old[f"{m}_rank"] == new[f"{m}_rank"] for m in METHODS):
            continue
        affected = [r for r in claims[k] if r["P1"] != r[policy]]
        row = {"model_id": k[0], "reaction_id": k[1], "cluster_id": new["cluster_id"], "population": new["split"],
               "policy": policy, "expected": new["expected"], "removed_ecs": "|".join(sorted(set(old["eligible_ecs"]) - set(new["eligible_ecs"]))),
               "added_ecs": "|".join(sorted(set(new["eligible_ecs"]) - set(old["eligible_ecs"]))),
               "suppressed_or_added_claims": "|".join(f'{r["ec"]}:{r["source"]}:{r["qualifier_family"]}:{r["qualifier"]}:'
                                                   f'{r["associated_id"]}:other_source={r["same_ec_other_source"]}' for r in affected),
               "cutoff_changes": "|".join(f"{m}@{n}:{'recovered' if hit(new[f'{m}_rank'], n) else 'lost'}"
                                          for m in METHODS for n in KS
                                          if hit(old[f"{m}_rank"], n) != hit(new[f"{m}_rank"], n)),
               "prior_rrf_top10": old["rrf_top10"], "revised_rrf_top10": new["rrf_top10"]}
        for m in METHODS:
            row[f"prior_{m}_rank"] = old[f"{m}_rank"]
            row[f"revised_{m}_rank"] = new[f"{m}_rank"]
        output.append(row)
    return output


def evaluate(inputs):
    started = perf_counter()
    cfg, truth, scores = score_lists(inputs)
    claims = defaultdict(list)
    for r in rows(HERE / "ec_claim_inventory.csv"):
        if r["policy_scope"] == "True":
            claims[key(r)].append({**r, **{p: r[p] == "True" for p in POLICIES}})
    validation = sorted(inputs.val_keys)
    positive_may = sorted(k for k, refs in truth.items() if k[0] == MAY and refs)
    ec = [k for k in validation if scores[k, "P4"]["eligible_ecs"]]
    affected = [k for k in validation
                if any(scores[k, p]["bm25_index"] != scores[k, "P1"]["bm25_index"] for p in ("P2", "P3", "P4"))]
    cohorts = [("validation", "all", validation), ("validation", "any_eligible_ec", ec),
               ("validation", "revised_query", affected), (MAY, "reviewed_positive", positive_may)]
    all_metrics, all_pairs, strata = [], [], []
    for population, cohort, subset in cohorts:
        if subset:
            all_metrics.extend(metrics(subset, cohort, scores, population))
            all_pairs.extend(paired(subset, cohort, scores, population, cfg))
    for mid in sorted({k[0] for k in validation}):
        subset = [k for k in validation if k[0] == mid]
        strata.extend(metrics(subset, f"model/{mid}", scores, "validation"))
    for cluster in sorted({scores[k, "P0"]["cluster_id"] for k in validation}):
        subset = [k for k in validation if scores[k, "P0"]["cluster_id"] == cluster]
        strata.extend(metrics(subset, f"cluster/{cluster}", scores, "validation"))
    groups = defaultdict(set)
    for k in validation:
        for r in claims[k]:
            if r["P4"]:
                groups[f'{r["source"]}/{r["qualifier_family"]}/{r["qualifier"] or "none"}'].add(k)
    for group, group_keys in sorted(groups.items()):
        strata.extend(metrics(sorted(group_keys), group, scores, "validation"))
    table("metrics.csv", all_metrics)
    table("paired_comparisons.csv", all_pairs)
    table("qualifier_stratified_results.csv", strata)
    table("reaction_level_results.csv", scores.values())
    table("rank_change_diagnostics.csv", analysis_rows(scores, truth, claims))
    counts = []
    for pop, subset in (("validation", validation), (MAY, [k for k in truth if k[0] == MAY])):
        for p in POLICIES:
            cohort = [scores[k, p] for k in subset]
            counts.append({"population": pop, "policy": p, "n": len(cohort),
                           "eligible_ec_claims": sum(r["eligible_claims"] for r in cohort),
                           "ec_enriched_reactions": sum(bool(r["eligible_ecs"]) for r in cohort),
                           "changed_vs_P0": sum(r["bm25_index"] != scores[key(r), "P0"]["bm25_index"] for r in cohort),
                           "changed_vs_P1": sum(r["bm25_index"] != scores[key(r), "P1"]["bm25_index"] for r in cohort),
                           "lost_all_ec_vs_P1": sum(bool(scores[key(r), "P1"]["eligible_ecs"]) and not r["eligible_ecs"] for r in cohort),
                           "bm25_seconds_estimated": sum(r["bm25_seconds"] for r in cohort),
                           "dense_seconds_estimated": sum(r["dense_seconds"] for r in cohort),
                           "fusion_seconds_estimated": sum(r["fusion_seconds"] for r in cohort),
                           "bm25_median_tokens": np.median([r["bm25_tokens"] for r in cohort]),
                           "bm25_max_tokens": max(r["bm25_tokens"] for r in cohort),
                           "dense_median_tokens": np.median([r["dense_tokens"] for r in cohort]),
                           "dense_truncated": sum(r["dense_tokens"] > 256 for r in cohort)})
    table("policy_coverage_runtime.csv", counts)
    print(f"Scored {len(validation)} validation, {len(positive_may)} May positives, and 7 May no-match rows in {perf_counter()-started:.1f}s.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("reviewed_checkout", type=Path)
    evaluate(Inputs(ap.parse_args().reviewed_checkout.resolve()))

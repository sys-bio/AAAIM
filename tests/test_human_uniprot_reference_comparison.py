"""Checks for the paired human protein benchmark summary."""

import pandas as pd

from benchmark.scripts.run_human_uniprot_reference_comparison import compare_results


def test_comparison_uses_the_same_species_in_each_cohort(tmp_path):
    baseline = pd.DataFrame([
        {"model": "m1", "species_id": "single", "qualifier": "isVersionOf",
         "recall_exact": 0.0, "precision_exact": 0.0, "accuracy": 0},
        {"model": "m1", "species_id": "complex", "qualifier": "hasPart, hasPart",
         "recall_exact": 0.5, "precision_exact": 0.5, "accuracy": 1},
        {"model": "m1", "species_id": "extra", "qualifier": "hasProperty",
         "recall_exact": 1.0, "precision_exact": 1.0, "accuracy": 1},
    ])
    alias = baseline.copy()
    alias.loc[alias.species_id == "single", ["recall_exact", "precision_exact", "accuracy"]] = 1
    alias.loc[alias.species_id == "complex", ["recall_exact", "precision_exact", "accuracy"]] = 0
    baseline_csv = tmp_path / "baseline.csv"
    alias_csv = tmp_path / "alias.csv"
    baseline.to_csv(baseline_csv, index=False)
    alias.to_csv(alias_csv, index=False)

    result = compare_results(baseline_csv, alias_csv, tmp_path / "summary.json")

    assert result["single_protein"]["paired_species"] == 1
    assert result["single_protein"]["paired_accuracy_gain_count"] == 1
    assert result["single_protein"]["paired_mean_recall_delta"] == 1.0
    assert result["has_part"]["paired_species"] == 1
    assert result["has_part"]["paired_accuracy_loss_count"] == 1
    assert result["has_part"]["paired_mean_recall_delta"] == -0.5
    assert (tmp_path / "summary.json").is_file()

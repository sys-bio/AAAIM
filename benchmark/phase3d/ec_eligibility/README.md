# Phase 3D.7a EC eligibility comparison

This offline experiment compares the current Phase 3D.6 EC policy, two
qualifier filters, a minimal structural policy, and Hybrid B/A without ECs.
It runs on `feature/phase3d-retrieval-enrichment` at production base
`bdbcace`. The experiment is isolated under this directory.

| Policy | Validation fused Recall@10 | Changes vs P1 | May–Sershen rank 1 / Top 10 |
| --- | ---: | --- | ---: |
| P0 · no EC | 940/969 | 934 queries lose EC | 14/15 · 15/15 |
| P1 · current | 950/969 | Comparator | 15/15 · 15/15 |
| P2 · strict | 950/969 | 25 claims discarded, 10 queries lose all EC | 15/15 · 15/15 |
| P3 · context-aware | 950/969 | Same queries and ranks as P2 | 15/15 · 15/15 |
| P4 · minimal | 950/969 | Same queries and ranks as P1 | 15/15 · 15/15 |

Phase 3D.6 P0/P1 query hashes and Top-100 orders match for every component
and fusion, including May–Sershen. The 3,497 training reactions provide
metadata coverage only. The 969 validation reactions form the independent
retrieval split, but their EC provenance remains uncertain. The seven
May–Sershen no-match rows are separately listed and have no recall score.

- [Recommendation](method_recommendation.md) and [eligibility mechanism audit](eligibility_mechanism_audit.md)
- [Frozen policies](eligibility_policy.md), [configuration](config.json) and [provenance](provenance.json)
- [Claim inventory](ec_claim_inventory.csv), [qualifier coverage](qualifier_coverage_summary.csv) and [policy coverage and runtime](policy_coverage_runtime.csv)
- [Metrics](metrics.csv), [paired comparisons](paired_comparisons.csv), [reaction results](reaction_level_results.csv), [model, cluster and qualifier strata](qualifier_stratified_results.csv)
- [Error analysis](error_analysis.md), [rank-change diagnostics](rank_change_diagnostics.csv) and [May no-match candidates](may_no_match_candidates.csv)
- Figures in editable SVG and PNG for [qualifier and source coverage](figures/qualifier_source_coverage.svg), [Recall@10](figures/recall_at_10.svg) and [recoveries and losses](figures/recoveries_and_losses.svg)

### Reproduce

From the reviewed repository root, using the existing AAAIM environment:

```powershell
$exp = 'benchmark/integration_worktrees/phase3d_enrichment/benchmark/phase3d/ec_eligibility'
& .\aaaim\Scripts\python.exe "$exp/run.py" audit .
& .\aaaim\Scripts\python.exe "$exp/run.py" rank .
& .\aaaim\Scripts\python.exe "$exp/evaluate.py" .
& .\aaaim\Scripts\python.exe -m pytest "$exp/test_eligibility.py" -q
& .\aaaim\Scripts\python.exe "$exp/figures.py" --plot-libs benchmark/case_studies/may_sershen_retrieval_ablation/_plot_libs
```

Use the same reviewed assets and offline model cache as Phase 3D.6. If
Matplotlib is already installed in the venv, omit `--plot-libs`.
`audit` reads only allowlisted SBML and frozen label-free evidence, then
freezes queries and policy definitions. `rank` verifies the freeze and
stores full-catalog component rankings as uint16 catalog positions via
`component_rankings.npz` and the paired indexes in `ranking_index.jsonl.gz`.
RRF uses the frozen first 100 from each component, with the original
identifier-ordered tail for zero scores. `evaluate.py` verifies checksums
and reconstructs fusion before opening the allowlisted reference projection.
Full orders allow reproducible MRR. No package or database download is
needed.

The supplemental P4 audit reused all 1,908 lexical and 971 dense orders
from the initial P0–P3 freeze after checking input identities. No new
ranking was needed. The comparable per-preset time estimates are sums of
the observed unique-query timings, including amortized dense batch time.
P1 took about 1.8 seconds more lexical time than P0 across 969 reactions.
Dense input, runtime estimates and the 447 truncated dense queries are
identical across policies. The median lexical length is 42 tokens for P0
and 52 for all EC arms. Six synthetic tests passed.

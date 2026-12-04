# Phase 3D.6 retrieval integration

This worktree is based on `origin/main` at `80a6c1b`. The public grounded
reaction workflow has five retrieval-query presets. Baseline remains the
default. The batch replay has 969 frozen validation reactions and the reviewed
22-reaction May–Sershen case study. Its outputs measure candidate retrieval.

## Review the results

- [Method recommendation](method_recommendation.md) and [implementation summary](implementation_summary.md)
- [Query parity](query_parity_report.md), [archived baseline verification](baseline_verification.json) and [regression analysis](regression_analysis.md)
- [Metrics](metrics.csv), [paired changes](paired_comparisons.csv), [validation reactions](reaction_level_results.csv) and [May–Sershen reactions](may_sershen_regression.csv)
- [Runtimes](runtime_analysis.csv), [query lengths](query_length_analysis.csv) and [provenance](provenance.json)
- [Cache compatibility](cache_compatibility_report.md) and [downstream evaluation proposal](downstream_evaluation_proposal.md)

## Reproduce offline

From the integration worktree, run the following with the AAAIM environment.
Use the checkout containing the reviewed Phase 3D.5b outputs, validation-label
population gate, and May–Sershen cache with the verified extracted encoder and
document matrix.

```text
<AAAIM python> benchmark/phase3d/integration/replay.py <reviewed checkout>
<AAAIM python> -m pytest tests/test_public_rrf_grounded.py -q
```

Set `AAAIM_TEST_ENCODER_DIR` to the verified encoder directory to run the
encoder fixture. Set `AAAIM_TEST_FULL_CATALOG=1` to additionally exercise the
full-catalog public dry run. Use the installed CPU Torch and Transformers
packages. As in the earlier Windows replay, the AAAIM venv can append its
base installation's `Lib/site-packages` when those packages reside there.
No package or data download is part of this replay.

The replay builds queries from the verified validation projection and builds
May–Sershen queries through the native SBML and species-table entry point.
It runs the public dense scorer, BM25 and RRF, then freezes the new top 100
and query hashes before joining reaction references. The validation gate
frames excluded rows by key and leaves their payloads sealed. The historical
files, prepared requests, and result caches are read-only inputs where used.

The generated CSVs and JSON are in this directory. The compressed
`frozen_top100.jsonl.gz` records population, preset, reaction key, ordered
query digests (BM25 and dense), and three ordered top-100 lists (BM25, dense
and RRF) per row.

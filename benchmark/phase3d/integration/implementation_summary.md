# Implementation summary

`RetrievalResources.query_enrichment` selects the preset at the existing
public reaction-resource entry point. The reaction-only route accepts a
DataFrame, CSV or native species assertions. The combined route uses the
existing species stage and sends the complete recommendation table through
the same species evidence contract.

### Source and test files

- `core/reaction/query_enrichment.py` extracts participant and local EC evidence once, resolves local ChEBI and KEGG compound data, records claims and serializes both component queries.
- `core/reaction/species_evidence.py` preserves the original query and attaches opt-in context to each reaction.
- `core/reaction/retrieval.py` adds the preset to resources and uses separate component queries with the same catalog and scorers. The catalog and document cache is independent of the preset.
- `core/reaction/grounded.py` routes component queries and saves opt-in provenance. The original target and ordered Top-10 evidence still form the provider payload.
- `docs/rrf_grounded_api.md` documents presets, existing resources, provenance and interpretation.
- `tests/test_public_rrf_grounded.py` covers both public entry points, accepted and vetoed species evidence, ambiguous mappings, output and request identity, EC alternatives, and optional real CPU dry runs.

### Verification files

- `replay.py` verifies inputs, constructs all five query pairs, ranks from fresh CPU query embeddings, freezes label-free candidates and scores the permitted reactions and exact request identities.
- `integration_config.json`, `provenance.json` and `frozen_top100.jsonl.gz` describe and record the replay.
- `baseline_verification.json`, `metrics.csv`, `paired_comparisons.csv`, `reaction_level_results.csv`, `may_sershen_regression.csv`, `may_query_differences.csv`, `runtime_analysis.csv` and `query_length_analysis.csv` report comparisons, ranks, coverage, performance and truncation.
- `README.md`, `implementation_summary.md`, `query_parity_report.md`, `regression_analysis.md`, `cache_compatibility_report.md`, `downstream_evaluation_proposal.md` and `method_recommendation.md` explain reproduction, findings and adoption criteria.

The original participant block supplies existing direct KEGG IDs and any
supported identity alternatives. Exact mapping is additional evidence.
If one ChEBI identity maps to multiple compounds, they remain in
`mapped_alternatives` for review and do not contribute lexical votes.
Conflicting direct and mapped identifiers suppress the added name and
compound. Missing names or mappings produce an empty addition.

Complete ECs are eligible soft evidence under opt-in C presets. Incomplete
and malformed claims retain their declared source, raw value and syntax
status. Duplicate complete ECs appear once in retrieval, while each claim
remains in the sidecar. Confirmed target-derived claims are excluded in the
replay. Native SBML extraction reads reaction-local fields only and does not
consult the reaction catalog to resolve a target, verify an EC or filter a
candidate. Native claims carry uncertain provenance because a file rarely
proves the historical origin of a local annotation.

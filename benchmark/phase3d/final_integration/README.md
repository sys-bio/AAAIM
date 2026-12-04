# Phase 3D.8 final reaction-retrieval integration

Public grounded reaction annotation now uses P1 lexical enrichment and
the frozen compact Q2 dense representation by default. It uses the
verified Phase 3B epoch-1 inference archive and the existing reaction
catalog and fusion settings. Query and tokenizer parity passed on
969 validation reactions and the 22 native May–Sershen reactions.

- [Implementation](implementation_summary.md), [public API changes](public_api_change_summary.md), [selected method](selected_method.json) and [source commits](provenance.json)
- [Resource manifest](resource_manifest.json) and [checkpoint tensor equivalence](checkpoint_equivalence.json)
- [Query parity](query_parity_report.md), [validation metrics](validation_metrics.csv), [reaction-level regression](validation_regressions.csv), and [exact changed ranking positions](rank_position_differences.csv)
- [May–Sershen metrics](may_sershen_metrics.csv) and [May–Sershen reaction rows](may_sershen_regressions.csv)
- [Request and cache compatibility](cache_compatibility_report.md), [runtime and memory](runtime_memory_report.md), and [tests](test_report.md)

Run these commands from the primary reviewed checkout. The selected
archive and installed encoder must already be available in the same
local locations used for Phase 3D.6 and 3D.7b. The existing AAAIM
interpreter uses its installed CPU PyTorch and Transformers. No network
resources are needed to rerun this verification.

```powershell
$exp = 'benchmark/integration_worktrees/phase3d_enrichment/benchmark/phase3d/final_integration'
$research = 'benchmark/integration_worktrees/phase3d_query_representation'
& .\aaaim\Scripts\python.exe "$exp/resources.py" .
& .\aaaim\Scripts\python.exe "$exp/replay.py" . $research
& .\aaaim\Scripts\python.exe "$exp/diagnostics.py" . $research
```

`resources.py` runs the actual production CPU document encoder at batch
64 and records identity and checksums. `replay.py` validates that cache,
then uses the selected high-level query constructor, production BM25
and single-query dense ranker, and original RRF. It exercises native
May–Sershen through `annotate_model` with dry-run and blocked transport.
The validation path builds through the production serializers from the
verified frozen evidence projection. Candidate ranking precedes the
allowlisted reference join. Full orders are reproduced locally for
MRR. The Top-100 archive records the candidate freeze.
`diagnostics.py` verifies checkpoint tensors and explains the
few observed CPU Top-100 position differences.

The regeneration cache is ignored. Historical Phase 3D.6 and 3D.7a
scripts with their transitional query presets should be replayed
from the pinned `bdbcace` and `88cb4a0` source checkouts respectively.
No historical artifacts were rewritten.

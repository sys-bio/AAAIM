# Retrieval regression analysis

| Preset | Validation Recall@10 | Recovered / lost against baseline | May–Sershen Recall@1 / Recall@10 |
| --- | ---: | ---: | ---: |
| Baseline | 923/969 | 0 / 0 | 1/15 / 6/15 |
| Shared A | 938/969 | 17 / 2 | 12/15 / 13/15 |
| Hybrid B/A | 940/969 | 17 / 0 | 14/15 / 15/15 |
| Shared AC | 950/969 | 28 / 1 | 13/15 / 15/15 |
| Hybrid BC/A | 950/969 | 29 / 2 | 15/15 / 15/15 |

All five validation recall and transition counts reproduced Phase 3D.5b.
Fresh BM25 reproduced all 969 Top-100 orders in every preset. For the
original archived baseline, dense matched 925/969 Top-10 orders and
32/969 Top-100 orders, and fusion matched 940/969 and 302/969 respectively.
The original dense run used CUDA float16 autocast. Different score
precision, batch shape and matrix-vector versus matrix-matrix scoring
can reorder near ties. No reaction changed its reference Top-10 status
in any component or fused configuration compared with Phase 3D.5b.
Fused Top-10 order matched on 940, 947, 947, 967 and 934 reactions in preset
order. [Baseline verification](baseline_verification.json)
[Reaction-level results](reaction_level_results.csv)

### Known EC losses

| Reaction | Paired fresh fused ranks | Diagnosis |
| --- | --- | --- |
| BIOMD0000000171 `T_pho` | Shared A → AC, 9 → 16. Hybrid B/A → BC/A, 9 → 16 | The reference moves up to BM25 rank 4 and remains outside the dense Top 100. Fused competitors displace it. |
| BIOMD0000000171 `T1_pho` | Hybrid B/A → BC/A, 3 → 11 | The reference moves to BM25 rank 1. Dense query and order are identical between the two hybrids, with the reference outside Top 100. The lexical change reorders fusion. |
| BIOMD0000000071 `vGPO` | Shared A → AC, 9 → 11. Hybrid B/A → BC/A, 8 → 11 | The superseding candidates have stronger combined support. Under BC/A the reference is BM25 rank 1 and dense rank 33. It was already outside the original baseline Top 10. |

The affected paired ranks match the historical experiment. None of the
three cases truncates the dense representation. The exact query parity
and stable ranks support component disagreement and RRF suppression as
the explanation. The historical catalog linked each reference to a
supplied EC. A complete EC claim may still be chemically inappropriate
or absent from the catalog. The original target chemistry and the
candidate equations and enzyme fields can reveal a mismatch to a reviewer
or grounded selector. The model-local EC claim itself is in the sidecar.
An optional reviewer diagnostic could display the supplied and candidate
ECs side by side if requested in a later change.

### May–Sershen no-match cohort

All seven reactions still returned ten candidates. Hybrid BC/A rank one
included R10517 (`v14`), R00700 (`v15`), R00112 (`v17`), R12031
(`v18`), R00086 (`v20` and `v22`), and R09696 (`v21`). Inspecting the
catalog definitions shows common cofactors and generic reaction motifs can
dominate these lists. For example, the first candidates for `v20` and
`v22` share the same ATP hydrolysis equation. All seven retain their
reviewed no-match status. They are candidates for an abstention evaluation.
[May–Sershen ranks](may_sershen_regression.csv)

### CPU workload

For 969 reactions, the replay attributed 72.37 s to baseline, 74.18 s to
Hybrid B/A and 75.49 s to Hybrid BC/A. The latter two add about 1.9 and
3.2 ms per reaction. These are workload estimates from fresh rankings
grouped by exact query, with batched dense encoding time apportioned across
the batch. The online API can have different latency because it retrieves
per reaction. In the replay, resource loading took 0.23 s, validation
projection extraction took 0.09 s and construction took about 0.01 s per
preset across 969 reactions. Native May–Sershen parsing plus extraction and
query build took about 0.15 s per pass over 22 reactions. Loading the
catalog, verified cached document matrix, encoder and fixture took 4.60 s.
The public cold route computes its own document embeddings.

The document matrix occupies 18.0 MiB and is shared across all presets.
A separate Python allocation measurement of first chemical-resource
loading retained about 39.9 MiB and peaked at 48.6 MiB. It includes both
in-process dictionaries and excludes the already-loaded native libraries,
per-reaction data and process-level memory. Existing species stages can
already have those dictionaries loaded. Dense truncation counts were
418 for baseline, 447 for A and the hybrids, and 493 for Shared AC out of
969. None of the 22 May–Sershen queries was truncated.
[Runtimes](runtime_analysis.csv) [Query lengths](query_length_analysis.csv)

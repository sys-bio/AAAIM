# Cache and exact request compatibility

The production catalog and document-vector state is scoped by catalog
path, encoder path, device and batch size. Query presets share that
state. Production ranks each request directly. The offline replay memoizes
each ranking by exact input text within its component on the fixed CPU
backend. The per-reaction sidecar preserves both strings and the resource
hashes, while the provider request still hashes the full wire body.
Candidate score, component rank and order changes can invalidate response
reuse even when the set of ten IDs stays constant.

| Preset vs fresh public baseline | Validation sets changed | Orders changed | Requests changed | Requests identical |
| --- | ---: | ---: | ---: | ---: |
| Shared A | 149 | 161 | 166 | 803 |
| Hybrid B/A | 114 | 132 | 136 | 833 |
| Shared AC | 865 | 934 | 942 | 27 |
| Hybrid BC/A | 852 | 928 | 937 | 32 |

The identical-request column gives the maximum reusable public baseline
responses if valid terminal results already exist for the exact request
hashes. For a full paired validation evaluation with no compatible cache,
the unique request counts would be 1,105 for Hybrid B/A and 1,906 for
Hybrid BC/A, including the 969 fresh-baseline requests. The proposed study
uses a smaller cohort. [Paired results](paired_comparisons.csv)

The archived Phase 3C pilot used a different provider model and prompt.
Across 163 requests, zero complete payload identities match the public
baseline or its four enriched variants. In the reviewed May–Sershen
archive, 22/22 baseline payloads match. Of the enriched payloads, Shared A
matches two and Shared AC matches one. Hybrid B/A and BC/A each require
22 new enriched requests for all 22 May–Sershen reactions if such a run is
authorized. Archive compatibility identifies possible reuse. It does not
assert that every archived response reached a reusable terminal state.

The dry run and mocked tests exercised public request construction, schema
parsing and response validation. The replay used local payload construction
without invoking transport. Luna's prepared requests and Phase 5 frozen
artifacts were untouched.

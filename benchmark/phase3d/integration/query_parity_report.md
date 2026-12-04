# Query parity

All 9,690 validation component inputs reproduced their Phase 3D.5b query
texts. This covers 969 reactions, five presets and two component inputs per
preset. All 969 baseline prefixes were carried verbatim into each preset.
When eligible C was absent, Hybrid BC/A yielded the same pair of queries as
Hybrid B/A. The replay reuses a fresh component ranking only when the query
text matches exactly within that component on the same backend.

The validation replay uses the previously reviewed projection of participant
identity, roles and stoichiometry, and the EC ledger. The integration resolves
the ChEBI names and compound IDs from pinned resources and serializes them
with the production functions. This isolates what the experiment actually
validated. The native SBML extraction and public workflow are checked by the
May–Sershen run and the integration tests. Generic modifier CVTerms and
explicitly EC-labelled enzyme variables have operational coverage in native
SBML; their performance is outside the frozen validation projection.

Native May–Sershen extraction preserves the original query for all 22
reactions. It reproduces 154 of 220 component queries exactly. The 66
differences are the same 11 reactions across the six component slots
containing A. The earlier May experiment repeated an unchanged label such as
`NADH` in its canonical suffix. The integration omits redundant labels
following the Phase 3D.5b policy. B, BC, and original queries match.
[May query differences](may_query_differences.csv)

The encoder retains its 256-wordpiece limit. The query-length table measures
total untruncated length including special tokens and flags which query
representations cross the cutoff. The BM25 column uses the runtime's lexical
tokenizer and reports the full query. [Query lengths](query_length_analysis.csv)

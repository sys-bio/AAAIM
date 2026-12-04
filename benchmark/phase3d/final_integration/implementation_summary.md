# Final implementation

- `core/reaction/compact_query.py` ports the frozen Q2 text transformation. It retains the equation and the original ChEBI and direct KEGG evidence. It integrates accepted canonical names and removes exact duplicate species IDs within their participant description. A canonical name that cannot be associated with a recognized participant falls back to the original query. No evaluated Q2 query takes that malformed-record fallback.
- `core/reaction/query_enrichment.py` reuses the Phase 3D.6 participant and EC extractor. Its fixed dispatch appends B and C only for lexical retrieval and sends the accepted name evidence through Q2. EC completeness, provenance, and structural eligibility are unchanged from P1.
- `core/reaction/species_evidence.py` builds both retrieval inputs on every grounded reaction call. SBML and accepted species-table identities go through the existing species evidence contract. The original target is retained separately.
- `core/reaction/grounded.py` retrieves with the two selected inputs. It records query and resource identity in the evidence sidecar. The provider receives the original target and the same evidence schema and request options as before.
- `core/reaction/retrieval.py` removes the transitional resource field, keeps the bounded local retriever cache, and exposes the verified weight and tokenizer hashes in retrieval provenance. The scoring formula, candidate depth, catalog and tie breaks remain the same.
- The public workflow docstring, README, example, API guide, and public API tests describe and exercise the selected method. The legacy frozen-plan verifier explicitly identifies its comparisons as historical.

Fork main was verified at `80a6c1b`. The implementation branch begins
at `88cb4a0`, a descendant of the reviewed `bdbcace` implementation.
There were no intervening fork-main changes to reconcile. The roadmap
was read at `10df2f388`. No separate EC-eligibility branch exists on the
fork. Its verified experiment is tracked at `88cb4a0`. Q2 and the
checkpoint decision were read from the query representation branch
at `b46a0a4`. No research branch was merged into implementation.

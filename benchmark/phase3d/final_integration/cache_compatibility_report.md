# Retrieval and request compatibility

The in-process retriever cache uses local catalog and encoder paths,
device, and batch size. Its catalog and encoder payloads are checked
against the frozen hashes. Document provenance records the checkpoint,
tokenizer, document-template and encoder settings. The regression
matrix also records precision, CPU thread settings, dependency
versions, and digest. We regenerated documents at batch 64 for the
production CPU regression. The production API has no on-disk
document or retrieval-results cache.

The JSONL retrieval-query digest now covers both actual query texts,
serializer versions, chemical resource hashes and the retrieval
fingerprint and ranking configuration. The historical target digest
still covers the original reaction query. The provider request digest
and response cache key cover the exact original target plus ordered
candidate records, including scores, component ranks and the remaining
provider options.

| Population | Reference candidates | Top-10 sets changed | Top-10 orders changed | Complete payloads changed |
| --- | --- | ---: | ---: | ---: |
| Validation | Historical Phase 3B | 854/969 | 932/969 | 942/969 |
| Validation | Phase 3D.6 baseline | 853/969 | 929/969 | 938/969 |
| Validation | Phase 3D.6 Hybrid BC/A | 105/969 | 151/969 | 157/969 |
| May–Sershen | Phase 3D.6 baseline | 22/22 | 22/22 | 22/22 |
| May–Sershen | Phase 3D.6 Hybrid BC/A | 16/22 | 20/22 | 20/22 |

All three counts are under the same public provider options. The
historical lexical and dense ranks are replayed into the same provider
serializer for a comparable diagnostic. These are freshly constructed
counterfactual payloads, so exact payload parity does not establish
that a historical response exists or can be reused. Rank scores can
change payload bytes even if the candidate order is identical. Compare
the complete request hash before reusing a response.

The May native dry run wrote its own local candidate and provider
payload sidecar. It made zero provider attempts. The historical Phase
3C, Phase 4, Phase 5 and Luna artifacts and plans were untouched.
[Per-reaction request digests](request_compatibility.csv)

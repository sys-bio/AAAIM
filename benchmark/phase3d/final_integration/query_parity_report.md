# Query parity and retrieval regression

Every validation reaction matched its frozen original target, P1 lexical
text and Q2 dense text byte for byte. The comparison uses the verified
participant and EC projection. It tests the integrated serializers and
selected policy, with no claim that all 969 SBML sources were re-extracted
as native public input. The May–Sershen test uses the original reaction
assessment SBML and the reviewed species recommendations at the public
`annotate_model` entry point. All 22 original and component queries match
the frozen May representations. Provider transport was blocked.

Token IDs, token-type IDs, attention masks, offset maps and special
tokens match for all 991 dense inputs. The 256-token limit includes
`[CLS]` and `[SEP]`. 421 of 969 validation queries exceed the limit. A
canonical-name entry is fully visible when a complete occurrence of the
entry's token span survives at the tokenizer offsets. The denominator
counts eligible canonical entries by reaction and species. 361 of 376
are fully visible. All 46 May canonical entries are fully visible,
and no paired May query truncates. A production input with a canonical
label whose participant record cannot be parsed keeps the original
dense query, which avoids a Q1 append fallback outside the benchmark.
[Per-reaction query and tokenizer checks](query_parity.csv)

| Production validation component | Hits@1 | Hits@5 | Hits@10 | Full-catalog MRR |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 860 | 933 | 944 | 0.92310 |
| Dense | 824 | 899 | 911 | 0.88658 |
| RRF | 879 | 935 | 950 | 0.93376 |

Primary denominator is 969, including ten reactions with no accepted
catalog document. The catalog-positive denominator is 959. P1 fused
cluster-macro Recall@10 is 84.54%. MRR uses the full 12,312-candidate
order, with accession-order zero-score ties for the RRF tail. The
metrics CSV includes reaction-micro, model-macro and cluster-macro
values and the matching research comparisons.
[Validation metrics](validation_metrics.csv)

## Numerical differences

Production matches all Top-10 orders in all three components on the
validation set. BM25 matches all Top-100 orders. Three dense rows
swap adjacent near ties in the Top 100, and one corresponding RRF
row changes at positions 25–29. The largest difference among
document-vector components from the regenerated matrix versus
the research matrix is about 1.19 × 10⁻⁷. Substituting the research
matrix alone leaves the scores of the affected candidate pairs
identical at single-query encoding. Recreating the research padded
query batches reproduces all three original dense Top-100 orders.
There were zero reference Top-10 recoveries or losses versus the
selected Q2 research result. Against the Phase 3D.7c matched CUDA
float32 frozen-checkpoint run, all 991 fused Top-10 orders also match.
[Exact changed rank positions](rank_position_differences.csv)
[CPU batch diagnostic](numerical_diagnostics.json)
[Matched CUDA comparison](cuda_float32_comparison.csv)

## May–Sershen

BM25, dense and RRF Top-100 orders match on all 22 reactions.
Fused Recall@1/5/10 is 14/15, 15/15, 15/15, and fused MRR is 0.96667.
The seven no-match reactions retain candidate lists and empty
reference ranks. They do not enter recall or MRR. These are retrieval
results on a reviewed development case study.
[May metrics](may_sershen_metrics.csv) [May reaction rows](may_sershen_regressions.csv)

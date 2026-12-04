# Retain current EC eligibility for Phase 3D.7b

Carry P1 forward as the fixed metadata-assisted comparator and P0 as the
conservative control. Defer any production qualifier gate or expansion
to P4. Strict and context-aware filtering removed data from 10/969
validation reactions in only three clusters. It produced no fused
Recall@10 gain, lost one BM25 Top-10 reference, and moved some useful
fused references later. P3 provided the same queries as P2. P4 added
no complete evidence beyond P1, so their identical results cannot
establish how linked-species ECs with unverified catalytic roles behave.

| Check | Recommendation | Evidence |
| --- | --- | --- |
| Explicit EC and syntactic completeness | Retain | Keeps extraction tied to observable data. The 317 extra incomplete or malformed audited claims supplied no complete code for a ranking comparison. |
| Structural reaction linkage | Retain | Defines scope reproducibly and prevents model-wide propagation. Reactant, product and modifier roles do not establish which entity catalyzes the reaction. |
| Modifier or enzyme-ID rules | Defer changing the existing scope | P4 evaluated a simpler locality rule and added no new eligible code on the permitted cohorts. There is no empirical comparison of useful versus irrelevant linked-species evidence here. |
| Deterministic catalytic certification | Leave out of retrieval eligibility | Production has no such certification. The tested inputs and qualifier meanings cannot provide it. Record observable linkage and role. |
| Biological or model qualifiers | Keep as provenance | Strict filtering moved some accepted references earlier and others later. It did not improve fused Recall@10, and the context-aware exception had no empirical coverage. |
| Uncertain historical origin | Keep as provenance and report separately | All eligible validation EC claims were uncertain. Excluding all uncertainty yields P0. Curating the formal relation cannot determine how the author obtained the code. |
| Confirmed target-derived links | Retain the benchmark exclusion | Eligibility must not use the reference reaction to supply EC evidence. The current benchmark inventory has no confirmed target-derived claim in a query. |
| Deduplication and soft BM25 weighting | Retain | Duplicate claims are common in one validation model. A single lexical vote preserves unique EC evidence, while chemistry and dense ranking can still inform fusion. |

These results support a stable comparator for the compact-query phase.
They leave the value of EC-assisted retrieval across equally weighted
clusters unresolved, and they are insufficient to validate a general
catalytic-eligibility policy on models with distinct metadata
conventions. Production code and public defaults remain unchanged.

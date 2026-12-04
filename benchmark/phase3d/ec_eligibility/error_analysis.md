# Rank changes and evidence brittleness

Restricting reaction EC qualifiers changes 10 validation BM25 queries and
all 10 fused Top-10 orderings. It changes the rank of an accepted reference
in nine. Two references rise to fused first place and two fall from fused
first place. Fused Recall@10 stays at 8/10 on the affected reactions, and
at 950/969 overall. Shared dense input makes its rank unchanged in every
comparison. The CSV records all changed ranks and cutoffs, removed ECs,
source entities and qualifiers. No independent EC source replaced the
removed code in these cases. [Rank-change diagnostics](rank_change_diagnostics.csv)

| Reaction | Removed qualifier | BM25 rank P1 → P2 | Dense rank | Fused rank P1 → P2 | Observed effect of withholding EC |
| --- | --- | ---: | ---: | ---: | --- |
| BIOMD0000000017 `R11` | `hasVersion` | 2 → 1 | 4 | 2 → 1 | The accepted reference overtakes the leading candidate. EC was misleading for early ranking in this case. |
| BIOMD0000000017 `R2` | `hasVersion` | 1 → 2 | 1 | 1 → 1 | The query loses BM25 rank one, which fusion restores. |
| BIOMD0000000042 `reaction_1` | `hasPart` | 2 → 217 | 1 | 1 → 9 | The ECs were useful lexical evidence even with a component relationship. Dense rank one keeps the reference retrievable in Top 10. |
| BIOMD0000000042 `reaction_3` | `hasPart` | 1 → 1 | 2 | 2 → 1 | A different distribution of lexical support allows the accepted reference to lead fusion. |
| BIOMD0000000042 `reaction_5` | `hasPart` | 1 → 4 | 1 | 1 → 1 | The prior ECs helped lexical ordering. |
| BIOMD0000000061 `vlpGlyc` | `hasPart` | 1 → 2 | 3 | 1 → 2 | Removing the ECs moves a competing candidate ahead. |
| BIOMD0000000061 `vlpPEP` | `hasPart` | 1 → 4 | 1 | 1 → 1 | The prior ECs helped lexical ordering. |
| BIOMD0000000063 `Vgapd` | `hasPart` | 20 → 298 | 34 | 22 → 58 | Lexical support drops outside RRF's component window and the reference leaves fused Top 50. |
| BIOMD0000000245 `r3` | `hasVersion` | 22 → 23 | 18 | 18 → 21 | A small lexical movement drops the reference from fused Top 20. |

Retrieving a reference earlier shows that the supplied metadata helped
the retrieval system for that benchmark unit. It does not prove that
every EC describes the full modeled transformation or that the original
annotation was independently curated. The reciprocal examples show why
formal qualifier correctness is an incomplete criterion for retrieval.
For example, `hasPart` plausibly conveys some chemistry of a lumped
reaction while providing incomplete information about the composite.

Adding ECs under P1 compared with P0 recovers 13 fused Top-10 references
and loses three, yielding +1.03 percentage points reaction-micro. Six
of 12 clusters improve, one worsens and five tie. The cluster-macro
change is −0.21 points, with cluster-resampled 95% intervals of roughly
0.00 to +5.33 points for the micro change and −10.99 to +7.43 points for
the cluster-macro change. With only three affected clusters for strict
filtering, the observed zero Top-10 difference under P2/P3 has limited
external meaning. Rankings under P4 are identical to P1.
[Paired comparisons](paired_comparisons.csv)

All EC policies put the 15 May–Sershen references first. All seven
reviewed no-match reactions still return a full candidate list. Their
lists are recorded for future abstention analysis.
[No-match candidate lists](may_no_match_candidates.csv)

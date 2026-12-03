# MaySershenTBME2016 — annotation review

**Status (2026-11-12):** The staged species and reaction runs are complete. Review columns are on the AAAIM output tables. Fresh KEGG and ChEBI records (retrieved 2026-11-12) were used only for this review. AAAIM's local reference files were left unchanged.

The model is the May and Sershen TBME 2016 kinetic model of *Mycobacterium tuberculosis* central metabolism during oxygen depletion ([10.1109/TBME.2016.2605701](https://doi.org/10.1109/TBME.2016.2605701)). Table I of the paper is the reaction reference. The received SBML has no species or reaction annotations.

## Scores

| Review | Count | Reading |
| --- | ---: | --- |
| Species participants submitted | 23 | The non-EC reaction participants. The other 63 species are gene-expression variables and were left out of this batch. |
| Species predictions accepted | 19/21 | ChEBI identity agrees with the model symbol, Table I, and the current ChEBI/KEGG record. |
| Species prediction rejected | 1/21 | `NAD` was given the oxidation-unspecified ChEBI entry. |
| Species prediction unresolved | 1/21 | `PI_` is a phosphate class, and the model does not state the ion. |
| Species abstentions accepted | 2/2 | `Biomass` and `Degrade`. |
| Reaction predictions accepted | 4/6 | The retained KEGG ID matches the Table I reaction and, where the EC is current, its KEGG reaction. |
| Reaction predictions rejected | 2/6 | Both isocitrate dehydrogenase steps were given the NAD enzyme, EC 1.1.1.41. |
| Supported reactions with no retained ID | 7/22 | A current EC reaction matches Table I, and the ranked table is blank. |
| Appropriate reaction abstentions | 8/22 | Lumped respiratory steps or aggregate drains. |
| Reaction unresolved | 1/22 | ATP synthase. The successor EC and the Table I proton stoichiometry diverge. |

AAAIM's own metrics have no accuracy value because the received model has no annotations to score against. Species metrics record 21 predictions over the full 102 species (65.9 s, GPT-5 mini). Reaction metrics record 6 predictions over 22 reactions (109.2 s, of which 68.6 s was ranking).

## How the run was constrained

The received file is unchanged. Its SHA-256 is `af6d605c2c4e03a67b3257fdb35a466e1439414ec6b0478233a7bb5826e3b242`, recorded in [preparation_manifest.json](../results/MaySershenTBME2016/preparation_manifest.json).

The reaction pass used an assessment copy of that file. In the received model the 16 EC-labelled species are reactants in 20 reactions and also appear in the kinetic laws. The assessment copy moves those 20 reactant references to SBML modifiers, keeps all 22 reactions, and has no libSBML consistency errors. Compound stoichiometry is unchanged. EC numbers were held out of the predictor and used only at review.

The species batch was the 23 compound participants. The 63 `Gn*` species are gene-expression variables for the loci in Table I (for example `GnIcd1`, `GnNuoA`, `GnAtpA`). They were not sent to ChEBI. The EC modifiers were not sent to UniProt or NCBI Gene. An EC number does not identify one protein, and this run did not build accession labels.

The metrics file does not store the call. The arguments below are the ones fixed by the outputs: the model basename `MaySershenTBME2016.xml`, one row per species, GPT-5 mini `gpt-5-mini-2025-08-07`, `validation` and `source_fidelity` both true, two LLM requests (name normalization, then ranking of all 21 predicted species), and match scores that are exact-name hit fractions. Ranking runs only when `top_k` is larger than `n_return`, and a species is sent to the ranker only when it has more hits than `n_return`. Twelve predicted species had only two name hits, so `n_return` was 1 and `top_k` was 3. `method="direct"` is the lookup that produces those fractions. `context=True` is the default; it applies to name normalization only. The species-id order is their order in the received SBML.

```python
from core import annotate_model

annotate_model(
    model_file="/Users/luna/Desktop/CRBM/AMAS_proj/useCase/MaySershenTBME2016.xml",
    annotate="species",
    llm_model="gpt-5-mini-2025-08-07",
    entity_type="chemical",
    database="chebi",
    method="direct",
    top_k=3,
    n_return=1,
    validation=True,
    source_fidelity=True,
    context=True,
    species_ids=[
        "ACCOA", "FAD", "GLY", "COA", "FADH2", "MAL", "ICIT", "OA", "CIT",
        "SUCC", "FUM", "GLX", "NADH", "NAD", "SUCCSAL", "AKG", "PI_", "H",
        "ADP", "ATP", "Biomass", "O2", "Degrade",
    ],
    save_to="tests/useCase/results/MaySershenTBME2016/run01",
)
```

The reaction pass was given the 19 ChEBI rows marked correct at that time. `ICIT` and `MAL` were still unresolved on protonation, and `Biomass` and `Degrade` have no chemical ID. The saved candidate indexes match that 19-row input exactly: `R01324` was alphabetical candidate 6 of 13, `R00709` was 15 of 62, `R00272` was 1 of 3, `R00713` was 7 of 14, and `R00408` was the only candidate. Those indexes are alphabetical positions in the unscored candidate list. They are not similarity ranks. The final species review below accepts `ICIT` and `MAL`; the reaction table was not rerun after that change.

## Species review

Judgements are in [run01_species.csv](../results/MaySershenTBME2016/run01_species.csv), columns `correct_annotation`, `review_status`, `review_basis`, and `review_comment`.

Twenty-one rows are accepted. Nineteen of those are the ChEBI entries already written by AAAIM, including `ICIT` (CHEBI:30887) and `MAL` (CHEBI:30797). KEGG C00311 cites CHEBI:30887, and KEGG C00149 cites CHEBI:30797. Both selected entries are the neutral acids. The SBML gives no charge, and the metabolite identities agree with Table I. `Biomass` and `Degrade` are accepted abstentions.

Two rows changed after the fresh ChEBI and KEGG check:

| Species | AAAIM | Review | Basis |
| --- | --- | --- | --- |
| `NAD` | CHEBI:13389 | **incorrect.** The ranker kept CHEBI:13389. Retrieval had already returned CHEBI:15846 at the same score. CHEBI:13389 is NAD of unspecified oxidation state and has no KEGG compound accession. CHEBI:15846 is NAD+ and is the ChEBI record linked to KEGG C00003. The local bridge also returned NADH's C00004. | manuscript/context + ChEBI |
| `PI_` | CHEBI:24838 | **unsure.** CHEBI:24838 is the class of carbon-free phosphates. KEGG orthophosphate C00009 cites CHEBI:18367, phosphate(3−), and CHEBI:26078, phosphoric acid. The SBML states neither protonation nor a counterion. The reaction pass mapped CHEBI:24838 to C13197, dipotassium hydrogen phosphate. | manuscript/context + ChEBI |

Two accepted identities still lack a current ChEBI-to-KEGG accession, which is why several reactions below had no constrained candidate. CHEBI:36655 (`GLX`, glyoxylate) has none. CHEBI:30031 (`SUCC`, succinate(2−)) has none; KEGG C00042 cites succinic acid, CHEBI:15741.

### Why the ranker kept CHEBI:13389

Retrieval was not the failure. The saved synonyms `NAD+`, `nicotinamide adenine dinucleotide`, and `NAD` all normalize onto the same name-index keys, and the top 3 at `top_k=3` were:

| Order | ChEBI | Label | Hits |
| --- | --- | --- | --- |
| 1 | 13389 | NAD | 3/3 |
| 2 | 15846 | NAD(+) | 3/3 |
| 3 | 57540 | NAD(1−) | 2/3 |

13389 and 15846 tie. The index lists 13389 first, so it is shown first. The ranking call then keeps one identity. It kept 13389.

The name-normalization prompt does see the redox pair. With `context=True` it includes these lines from the received SBML, and no species names or model notes:

```text
$EC1p1p1p37 + MAL + NAD -> OA + NADH
$EC1p4p1p10 + GLX + NADH -> GLY + NAD
$EC1p6p5p3etc + NADH + 0.5 $O2 => NAD + 2 H
$EC1p6p5p3etc + NAD + H => NADH
$EC1p6p5p3etc_2 + NADH + 0.5 $O2 => NAD
$EC1p6p5p3etc_2 + NAD => NADH
```

The ranking prompt does not receive those equations, ChEBI definitions, or formulas. For NAD it receives the species id, the three synonyms, and the three labels. NADH is present only as another species in the same batched call. Because every unit in that call is a chemical, `source_fidelity` appends one instruction to the whole prompt: treat the literal SBML name as stronger evidence than generated synonyms. These species have no `name` attribute, so the literal name is the id `NAD`. That instruction points at the candidate labeled NAD, CHEBI:13389, and away from the synonym `NAD+`.

The labels are still enough to choose 15846. `NAD+` is the first synonym, `NAD(+)` is one of the three offered labels, and NADH is a separate species. The ranker selected the unsuffixed parent anyway. The missing reaction lines and the literal-name instruction make that choice the easy one.

A later run with the same `top_k=3` and `n_return=1` offers the same three IDs and the same instruction, so it can select 13389 again. Three changes would stop that:

1. Give the ranker the reaction lines already built for name normalization. For NAD those lines show it being made from NADH and consumed to make NADH.
2. Do not let the literal-name rule choose an oxidation-unspecified parent when a same-score candidate matches an oxidation-specific synonym and the model also contains the reduced partner. Here that rule would keep CHEBI:15846 and drop CHEBI:13389 before the ranker is asked.
3. For this table, replace the selected NAD annotation with CHEBI:15846. The review column already names that ID. The reaction pass should be repeated after the replacement, because CHEBI:13389 was bridged to both C00003 and C00004.

## Reaction review

Judgements are on both reaction tables, which carry the same review columns. Rows AAAIM did not emit are included with an empty `annotation` and `status` `not predicted`, so the blank results sit next to the six retained IDs. `review_basis` is `direct EC match` when the fresh EC-to-reaction link decides the row, `manuscript/context` when the equation or the paper decides it, and `EC match and manuscript` when both agree.

| ID | SBML equation | Table I enzyme | AAAIM | Review ID | Status |
| --- | --- | --- | --- | --- | --- |
| v1 | OA + ACCOA <=> CIT + COA | citrate synthase, 2.3.3.1 |  | R00351 | incorrect |
| v2 | CIT <=> ICIT | aconitase, 4.2.1.3 | R01324 | R01324 | correct |
| v3 | ICIT <=> AKG | ICD1, 1.1.1.42 | R00709 | R00267 | incorrect |
| v4 | ICIT <=> AKG | ICD2, 1.1.1.42 | R00709 | R00267 | incorrect |
| v5 | AKG <=> SUCCSAL | 2-oxoglutarate decarboxylase, 4.1.1.71 | R00272 | R00272 | correct |
| v6 | SUCCSAL <=> SUCC | succinate-semialdehyde dehydrogenase, 1.2.1.16 | R00713 | R00713 | correct |
| v7 | SUCC + FAD <=> FUM + FADH2 | succinate dehydrogenase, 1.3.99.1 | R00408 | R00408 | correct |
| v8 | FUM <=> MAL | fumarase, 4.2.1.2 |  | R01082 | incorrect |
| v9 | MAL + NAD <=> OA + NADH | malate dehydrogenase, 1.1.1.37 |  | R00342 | incorrect |
| v10 | ICIT <=> GLX + SUCC | isocitrate lyase 1, 4.1.3.1 |  | R00479 | incorrect |
| v11 | ICIT <=> GLX + SUCC | isocitrate lyase 2, 4.1.3.1 |  | R00479 | incorrect |
| v12 | GLX + ACCOA <=> MAL + COA | malate synthase, 2.3.3.9 |  | R00472 | incorrect |
| v13 | GLX + NADH <=> GLY + NAD | glycine dehydrogenase, 1.4.1.10 |  | R00365 | incorrect |
| v14 | NADH + 0.5 O2 => NAD + 2 H | NADH dehydrogenase, 1.6.5.3 |  | none | correct |
| v15 | NAD + H => NADH | same modifier as v14; absent from Table I |  | none | correct |
| v16 | NADH + 0.5 O2 => NAD | NADH reductase, 1.6.5.3 |  | none | correct |
| v17 | NAD => NADH | same modifier as v16; absent from Table I |  | none | correct |
| v18 | FADH2 + 0.5 O2 => FAD + 2 H | respiratory succinate dehydrogenase, 1.3.99.1 |  | none | correct |
| v19 | ADP + PI + 4 H => ATP | ATP synthase, 3.6.3.14 |  | R00086 | unsure |
| v20 | 47 ATP => Biomass | growth drain on the ATP synthase modifier |  | none | correct |
| v21 | H => Degrade | proton sink |  | none | correct |
| v22 | ATP => Degrade | constitutive ATP drain |  | none | correct |

The four accepted predictions:

- **v2, R01324.** Citrate <=> isocitrate, EC 4.2.1.3. This is the overall aconitase reaction. KEGG also stores the two steps as R01325 and R01900. Isocitrate was withheld, so R01324 won from a 13-member citrate-only list.
- **v5, R00272.** The only current reaction for EC 4.1.1.71. Table I and the SBML omit the CO2 product.
- **v6, R00713.** EC 1.2.1.16 lists this NAD reaction and the NADP reaction R00714. The paper's cofactor tracking is NAD, and Table I's carbon transformation is succinate semialdehyde to succinate. The SBML step omits NAD, water, and NADH.
- **v7, R00408.** The SBML equation and the KEGG definition are the same FAD reaction. EC 1.3.99.1 is deleted and has no current KEGG link. The replacement, EC 1.3.5.1, points at the ubiquinone reaction R02164. The manuscript equation is the basis for accepting R00408.

The two rejected predictions are v3 and v4. R00709 is EC 1.1.1.41, isocitrate + NAD+ <=> 2-oxoglutarate + CO2 + NADH + H+. Table I assigns both ICD steps to EC 1.1.1.42, whose overall reaction is R00267, the NADP analogue. The paper states that NADP is omitted, and the SBML equation is ICIT <=> AKG. With isocitrate withheld, both steps were matched from 62 reactions that contain 2-oxoglutarate.

The seven blanks with a supported reference failed before a unique equation match. v1 (R00351), v8 (R01082), v9 (R00342), v12 (R00472), and v13 (R00365) include water, a proton, or ammonia that the SBML equation omits. v8 and v9 still returned no candidate when malate was supplied. v10 and v11 are R00479, isocitrate <=> succinate + glyoxylate. Isocitrate was withheld, and glyoxylate had no KEGG compound accession. v13's specific glycine reaction is R00365. R00145 and R00146 are the generic amino-acid reactions that share EC 1.4.1.10.

The eight appropriate blanks are the oxygen-lumped respiratory steps and the aggregate drains. EC 1.6.5.3 has been transferred to 7.1.1.2, whose reaction R11945 is NADH:ubiquinone oxidoreductase. The paper treats the quinone as implicit and writes oxygen as the acceptor, so R11945 was not used as a reference ID. v15 and v17 are extra SBML equations, NAD + H => NADH and NAD => NADH, and have no KEGG reaction. v20–v22 are the biomass, proton, and ATP sinks described in the paper.

v19 stays unsure. EC 3.6.3.14 has been transferred to 7.1.2.2, which links only to R00086, ATP + H2O <=> ADP + orthophosphate. Table I writes four protons and no water. The phosphate species was also bridged to a potassium salt, so a blank here is not a clean miss of R00086.

## Fresh EC check

The review links above come from the KEGG REST link and get operations on 2026-11-12. For the reference reactions that the local file already contains, its `ENZYME` field agrees with those records, including the empty enzyme field on R00408 and the presence of 7.1.2.2 on R00086. Three model EC numbers are obsolete in the current KEGG enzyme list: 1.3.99.1 is deleted, 1.6.5.3 has moved to 7.1.1.2, and 3.6.3.14 has moved to 7.1.2.2.

## Run with context_ranking=True (2026-11-16)

`context_ranking` now appends each species' reaction equations to its block in the identity-ranking prompt. The default is false, which leaves the previous ranking prompt unchanged. Name normalization is unchanged. The species call was the one above with `context_ranking=True`, saved under the `run02` prefix. It finished in 66 s, with the same two LLM requests and 21 predictions.

NAD was not fixed. The name step returned `NAD+`, `nicotinamide adenine dinucleotide`, and `NAD (oxidized)`. The third synonym has no name-index hit, so CHEBI:13389 and CHEBI:15846 again tied at 2/3 and 13389 was listed first. The ranking prompt included these equations:

```text
$EC1p1p1p37 + MAL + NAD -> OA + NADH
$EC1p4p1p10 + GLX + NADH -> GLY + NAD
$EC1p6p5p3etc + NADH + 0.5 $O2 => NAD + 2 H
$EC1p6p5p3etc + NAD + H => NADH
$EC1p6p5p3etc_2 + NADH + 0.5 $O2 => NAD
$EC1p6p5p3etc_2 + NAD => NADH
```

The ranker still kept CHEBI:13389. The review judgment is unchanged: the oxidized cofactor is CHEBI:15846.

Two other identities moved because the name step returned different synonyms, not because the ranking prompt gained equations:

| Species | Run 1 | Run 2 | Review |
| --- | --- | --- | --- |
| `GLY` | CHEBI:15428 glycine | CHEBI:29805 glycolate | **incorrect.** Table I and `GLX + NADH -> GLY + NAD` are glycine. Glycolate is a different product of glyoxylate reduction. |
| `MAL` | CHEBI:30797 (S)-malic acid | CHEBI:15589 (S)-malate(2−) | **correct.** KEGG C00149 cites both entries. This is the anion of the same acid. |
| `SUCC` | CHEBI:30031 succinate(2−) | CHEBI:26806 succinate | **correct.** Both names are succinate. Neither has a current ChEBI KEGG accession. |

The other 18 chemical judgments are unchanged, including the unsure phosphate row. Of 21 chemical predictions, 18 are accepted, 2 are rejected (`NAD`, `GLY`), and 1 is unresolved (`PI_`). Both aggregate abstentions remain appropriate.

The reaction pass used the assessment copy, `n_return=1`, and the 18 ChEBI rows accepted in this review. That set adds isocitrate and malate and withholds NAD, glycine, and phosphate. It retained 14 of 22 reactions in 150 s.

| ID | Run 1 | Run 2 | Review ID | Status |
| --- | --- | --- | --- | --- |
| v1 |  |  | R00351 | incorrect |
| v2 | R01324 | R01324 | R01324 | correct |
| v3 | R00709 | R00709 | R00267 | incorrect |
| v4 | R00709 | R00709 | R00267 | incorrect |
| v5 | R00272 | R00272 | R00272 | correct |
| v6 | R00713 | R00713 | R00713 | correct |
| v7 | R00408 | R00408 | R00408 | correct |
| v8 |  |  | R01082 | incorrect |
| v9 |  | R00342 | R00342 | correct |
| v10 |  | R00479 | R00479 | correct |
| v11 |  | R00479 | R00479 | correct |
| v12 |  |  | R00472 | incorrect |
| v13 |  |  | R00365 | incorrect |
| v14 |  |  | none | correct |
| v15 |  | R05875 | none | incorrect |
| v16 |  | R10517 | none | incorrect |
| v17 |  | R00700 | none | incorrect |
| v18 |  |  | none | correct |
| v19 |  |  | R00086 | unsure |
| v20 |  | R00086 | none | incorrect |
| v21 |  |  | none | correct |
| v22 |  | R00086 | none | incorrect |

Seven of the 14 retained IDs match the reference. v9, v10, and v11 are new hits: malate dehydrogenase R00342, and both isocitrate lyase steps R00479. Supplying isocitrate also narrowed v3 and v4 to R00267 versus R00709, and the ranker again kept the NAD enzyme.

Seven retained IDs are rejected. v15 is a ferredoxin reaction, v16 is an NADH oxidase rather than the lumped EC 1.6.5.3 step, v17 is a hydrogenase, and v20 and v22 assign ATP hydrolysis to the biomass and ATP sinks. v1, v8, v12, and v13 are still missing supported reactions. v14, v18, and v21 are still appropriate blanks. v19 stays unsure.

Review columns are on [run02_species.csv](../results/MaySershenTBME2016/run02_species.csv) and both run02 reaction tables.

## Repeat of the original call (2026-11-16)

The species drop and the reaction gain are separate effects. `context_ranking` does not change the name-normalization prompt, and the reaction annotator does not read it. Run 2 also fed the reaction pass a different compound set: isocitrate and malate were included, and NAD, glycine, and phosphate were withheld.

The original species call, without `context_ranking`, was repeated three times. The original reaction call was repeated on the same 19 ChEBI rows used for run 1, again with `n_return=1`. Tables are `repeat1` through `repeat3`.

| Species | Run 1 | Repeat 1 | Repeat 2 | Repeat 3 | Run 2 (`context_ranking`) |
| --- | --- | --- | --- | --- | --- |
| `GLY` | glycine 15428 | glycine 15428 | glycolate 29805 | glycolate 29805 | glycolate 29805 |
| `NAD` | NAD 13389 | NAD 13389 | NAD 13389 | NAD(+) 15846 | NAD 13389 |
| `MAL` | (S)-malic acid 30797 | (S)-malate(2−) 15589 | (S)-malic acid 30797 | (S)-malic acid 30797 | (S)-malate(2−) 15589 |
| `ICIT` | isocitric acid 30887 | isocitrate(3−) 16087 | isocitric acid 30887 | isocitric acid 30887 | isocitric acid 30887 |
| `SUCC` | succinate(2−) 30031 | succinate(2−) 30031 | succinate(2−) 30031 | succinate(2−) 30031 | succinate 26806 |

Glycine versus glycolate already flips on the original prompt: two of the four original-setting runs say glycolate. NAD(+) appears in one of those four runs and did not appear in the `context_ranking` run. Malate's acid and anion, and the two isocitrate entries, are the same metabolites; KEGG C00149 cites both malate IDs, and KEGG C00311 cites both isocitrate IDs. Succinate's extra form showed up only in run 2. The other 16 chemical IDs did not change across these five species runs.

All three reaction repeats retained the same six IDs as run 1: R01324, R00709, R00709, R00272, R00713, and R00408. None of the extra run 2 IDs appeared. Those extra hits, including the new malate dehydrogenase and isocitrate lyase matches, come from supplying isocitrate and malate, not from reaction-ranking noise and not from `context_ranking`.

## Why most reactions have no KEGG ID

Reaction annotation does not use RAG. `annotate="reactions"` sets `method="rulebased"` inside `annotate_single_model`, so a species `method` of `"direct"` or `"rag"` is not consulted. The rule-based stage maps the supplied ChEBI IDs to KEGG compounds and keeps a KEGG reaction only when every mapped model reactant is on that reaction's left side and every mapped model product is on its right side. Extra KEGG molecules are allowed. The opposite orientation is not searched. An LLM then sees the surviving candidates and the saved table keeps only the IDs it returns, at most `n_return`. A reaction with several candidates and an `UNK` reply is omitted. A reaction with no rule-based candidate is omitted before the ranker.

Run 1's invocation was not logged. The three repeats use the call below and return the same six IDs. `accepted_19` is the run 1 ChEBI rows for ACCOA, ADP, AKG, ATP, CIT, COA, FAD, FADH2, FUM, GLX, GLY, H, NAD, NADH, O2, OA, PI_, SUCC, and SUCCSAL. Isocitrate and malate are not in that table.

```python
from core import annotate_model

annotate_model(
    model_file="tests/useCase/results/MaySershenTBME2016/MaySershenTBME2016_reaction_assessment.xml",
    annotate="reactions",
    llm_model="gpt-5-mini-2025-08-07",
    species_recommendations_df=accepted_19,
    n_return=1,
    save_to="tests/useCase/results/MaySershenTBME2016/repeat1",
)
```

On that 19-row input the rule-based stage returns no candidate for v1, v9, and v11–v17. v1 is citrate synthase. KEGG stores R00351 as citrate + CoA on the left and acetyl-CoA + oxaloacetate on the right, which is the reverse of the SBML equation, so the subset test fails. The same stored-direction mismatch removes fumarase (R01082), malate synthase (R00472, v12), and glycine dehydrogenase (R00365, v13) even when their compounds are mapped. v9 and v11 are empty because malate and, for v11, isocitrate were withheld. v14–v17 are empty because the lumped oxygen and NAD-only equations do not sit inside one KEGG reaction. v8, v10, and v18–v20 do have candidates (6, 206, 755, 1136, and 755). Those pools are not specific, and the ranker returns no ID, so they are absent from the CSV as well. The six retained rows are the only ones the ranker answered.

Run 2 used the same function with the 18 ChEBI rows accepted in that review, including isocitrate and malate and excluding NAD, glycine, and phosphate:

```python
annotate_model(
    model_file="tests/useCase/results/MaySershenTBME2016/MaySershenTBME2016_reaction_assessment.xml",
    annotate="reactions",
    llm_model="gpt-5-mini-2025-08-07",
    species_recommendations_df=accepted_18,
    n_return=1,
    save_to="tests/useCase/results/MaySershenTBME2016/run02",
)
```

Supplying isocitrate and malate is what lets the same rule-based test find R00342 and R00479. It does not reverse R00351, R01082, R00472, or R00365, so those four stay missing.

## Artifacts

- [Species table](../results/MaySershenTBME2016/run01_species.csv) and [species metrics](../results/MaySershenTBME2016/run01_species_metrics.json)
- [Reaction table](../results/MaySershenTBME2016/run01_reactions.csv) and [ranked copy](../results/MaySershenTBME2016/run01_reactions_llm_ranked.csv)
- [Reaction metrics](../results/MaySershenTBME2016/run01_reactions_metrics.json)
- [context_ranking species table](../results/MaySershenTBME2016/run02_species.csv)
- [context_ranking reaction table](../results/MaySershenTBME2016/run02_reactions.csv), [ranked copy](../results/MaySershenTBME2016/run02_reactions_llm_ranked.csv), and [metrics](../results/MaySershenTBME2016/run02_reactions_metrics.json)
- Original-call repeats: [repeat1](../results/MaySershenTBME2016/repeat1_species.csv), [repeat2](../results/MaySershenTBME2016/repeat2_species.csv), and [repeat3](../results/MaySershenTBME2016/repeat3_species.csv), with matching `repeat*_reactions.csv` files
- [Received SBML copy](../results/MaySershenTBME2016/MaySershenTBME2016_source.xml) and [assessment copy](../results/MaySershenTBME2016/MaySershenTBME2016_reaction_assessment.xml)
- [Paper](../context/publications/MaySershenTBME2016/MaySershenTBME2016.pdf)

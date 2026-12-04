# Prespecified EC qualifier policies

The Phase 3D.5b metadata ledger shows that `is` and `isVersionOf` dominate
the permitted corpus, while some reaction ECs carry a part relationship,
a version relationship in the opposite direction, or no recognized biological
qualifier. These are observed annotation conventions. SBML Level 3 Core uses
a reaction EC link as its example for `bqbiol:isVersionOf`, because an
individual reaction can be an instance of a catalytic activity class.
`bqbiol:is` asserts a direct identity and is accepted here as a common
curation convention for a direct catalytic assignment. Qualifiers in the
model namespace describe model objects rather than their biological referents.
[SBML Level 3 Core, §6.5 and §6.6](https://sbml.org/specifications/sbml-level-3/version-2/core/release-2/sbml-level-3-version-2-release-2-core.pdf#page=108)
[SBML MIRIAM syntax](https://sbml.org/documents/elaborations/miriam_annotation_syntax/)

| Policy | Reaction EC CVTerms | Modifier-species EC CVTerms | Explicit supported EC labels |
| --- | --- | --- | --- |
| P0 | None | None | None |
| P1 | Current eligibility, regardless of qualifier | Current eligibility, regardless of qualifier | Retained |
| P2 | Biological `is`, `isVersionOf` | Biological `is`, `isVersionOf` | Retained |
| P3 | Biological `is`, `isVersionOf` | Biological `is`, `isVersionOf`, `hasProperty` | Retained |
| P4 | Any explicit local EC | Any explicit local EC on a linked reactant, product, or modifier species | Retained, including explicitly EC-marked names and IDs on all linked species |

For P3, `hasProperty` can assert a catalytic activity as a property of an
attached species when the referenced resource itself is an EC code. This
is a proposed interpretation for an explicitly linked modifier. Applying
that qualifier to a reaction is outside the proposed interpretation.
`hasPart`, `isPartOf`, `hasVersion`, homology and description qualifiers
do not directly assert the relevant activity. Strict and context-aware
policies also exclude unknown, absent and model qualifiers on CV resources.
All policies preserve audit rows, including excluded claims.
[SBML qualifier definitions](https://sbml.org/software/libsbml/5.18.0/docs/formatted/python-api/classlibsbml_1_1_c_v_term.html)

Eligibility starts with the production syntax and provenance gates. Explicit
reaction name/ID markings and attached structured enzyme IDs remain eligible
under P1–P3 even though no qualifier applies. Confirmed target-derived records
are ineligible. The benchmark applies the policies to the same frozen 3D.6
projection to isolate EC eligibility. Native extraction is audited separately
on the allowed training and validation SBML and is used for the May assessment
model. Uncertain provenance remains uncertain under every EC policy.

P4 retains P1 and adds previously unused explicit reaction and associated
species claims. It accepts exact four-field EC text, explicit EC markers,
structured enzyme IDs, and resource URIs in the supported EC namespaces.
The policy treats SBML structure as evidence of locality and records the
role and qualifier. Catalysis is unverified. Each EC is serialized once
as BM25 evidence. The dense query remains A in all five policies.

The planned contrasts are P1 vs P0 for adding uncertain model-local ECs,
P2 vs P1 for restricting qualifiers, P3 vs P2 for the modifier-property
exception, and P4 vs P1 for relaxing structural-role and extraction scope.
The last contrast is split into reaction-field and linked-species coverage
before scoring. Additional retrieval ablations are needed only when both
sources add unique complete ECs on disjoint or overlapping query rows.
Confirmed target-derived evidence remains excluded in every arm.

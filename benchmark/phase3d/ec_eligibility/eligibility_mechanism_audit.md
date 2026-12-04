# What the EC eligibility checks establish

| Current check | Input and exact effect | What it establishes and where it can fail |
| --- | --- | --- |
| Recognized EC resource | A libSBML CV resource matches the anchored `ec-code` or `ec` namespace, with a bare prefix, Identifiers.org HTTP(S), or MIRIAM URN. Percent escapes are decoded. Other URI families are outside the extractor. | The resource explicitly points to an EC namespace. A different resolver or private RDF layout could carry a useful code that libSBML or the matcher misses. |
| Explicit reaction text | The reaction name and ID may contain an EC marker followed by a numeric token, or start with the encoded form `EC1p2p3p4` unadorned or with an allowed suffix. Bare dotted text in a mixed name is not accepted. | The reaction itself supplies the code. The marker cannot identify the annotation author, the evidence used, or the intended enzyme in a compound label. |
| Reaction-level CVTerms | The extractor scans CVTerms attached to the target reaction and applies the URI and syntax checks. The biological qualifier accessor is recorded, with no qualifier gate. | Structural ownership of the annotation is observable. A reaction may be a lumped transformation whose `hasPart` ECs describe real substeps, or whose indirect ECs describe a misleading relationship. |
| Associated species CVTerms | The extractor checks a species' own EC CV resources only when the species is a modifier. It does not classify the species using protein identity or certify catalysis. | A modifier is structurally linked to the reaction. A modifier can be a catalyst, inhibitor or activator. The same check misses an EC-labelled reactant or product if the evidence is in a CVTerm instead of the specially encoded species ID. |
| Associated variable ID | Reactant and modifier species IDs matching the encoded EC pattern contribute a claim. Species names are not parsed and product IDs are outside this route. A plain modifier without EC evidence contributes nothing. | This supports a model convention such as May–Sershen's enzyme variables. It assumes the author's explicit code is relevant to the associated reaction. A catalyst encoded in a name, a product, or a different naming convention can be missed. |
| Syntax | Four numeric fields, with the first class 1–7, are required for retrieval. Claims with hyphenated levels are marked incomplete. Other captured text is malformed. Both retain provenance. | Field shape and completeness only. Valid syntax cannot establish that an EC is active, current, cataloged, or chemically consistent. Incomplete class evidence may have some relevance but was never tested as a query addition. |
| Provenance | A native claim receives uncertain historical provenance. The serializer excludes a claim explicitly tagged confirmed target-derived. There is no runtime test that deduces historical origin from a URI, qualifier or association. | The observable source and entity can be preserved. The original annotation's source remains unknown unless independently documented. Confirmed target-derived material would invalidate a benchmark comparison even if locally encoded. |
| Duplicate or conflicting claims | All captured source claims are retained. Serialization selects one occurrence for each EC, preferring reaction CVTerms, then reaction name and ID. Different complete codes can both contribute. | Duplicate tokens are prevented. Conflicts are not resolved, and there is no candidate rejection based on EC agreement. Several legitimate component activities can occur on one model reaction. |

In native production extraction, a model-namespace CVTerm may yield a
missing biological qualifier even though libSBML has a model qualifier
value. The experiment records the namespaces separately. Model qualifiers
refer to model objects. Biological qualifiers refer to biological entities
represented by those objects. The official reaction-to-EC example uses
`bqbiol:isVersionOf` to express membership in an activity class. An
experimental policy can describe that meaning without claiming the model
author used it consistently.
[SBML MIRIAM syntax](https://sbml.org/documents/elaborations/miriam_annotation_syntax/)
[SBML Level 3 Core EC example](https://sbml.org/specifications/sbml-level-3/version-2/core/release-2/sbml-level-3-version-2-release-2-core.pdf#page=108)

### Effects isolated by the audit

- Qualifiers. P2/P3 exclude 18 `hasPart` claims covering six validation reactions and seven `hasVersion` claims covering four. These ten rows span five models across three clusters, and all ten lose their entire EC suffix. Training has 42 analogous exclusions across 20 reactions, including `isPartOf`. The training changes were not scored.
- Participant role and inferred enzyme type. Across training, validation and May, P4 found zero additional complete linked reactant, product or modifier ECs beyond the common input. No role-only ranking ablation is distinguishable. Synthetic SBML tests establish that these sources would be picked up if present.
- Reaction-field scope. P4's audit recorded 317 additional captured incomplete or malformed reaction claims omitted from the complete-only frozen projection. Validation accounts for 35 incomplete and 10 malformed claims. Training accounts for 200 and 72. Native extraction already records these claims. P4 added no complete ECs here, so a reaction-scope-only ranking ablation would also be identical.
- Historical provenance. All 1,450 eligible validation claims in the P1 projection carry uncertain historical provenance. No confirmed target-derived claim entered a query. Removing all uncertain ECs is consequently the P0 contrast on these data. A confirmed-target-derived synthetic case verifies exclusion by every policy. This safeguard cannot be evaluated by admitting known target leakage.

For the controlled claims, 859 validation reactions use `is`, 65 use
`isVersionOf`, six `hasPart`, and four `hasVersion`. No projected reaction
uses two distinct CV qualifiers. Some models use one convention almost
exclusively. The indirect qualifiers concentrate in a few models and
clusters. All apparent blanks on 35 validation claim rows were `is` in
the original SBML, using the HTTPS qualifier namespace for records also
represented under the HTTP form. These same-source duplicates occur on
35 validation reactions and add no new EC query token. The one training
explicit name has no qualifier by design. May–Sershen has 20 structured
variable claims and no CV qualifier contrast. The inventory separates the
native parser view, historical projection, and P4 supplementary claims.

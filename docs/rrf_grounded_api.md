# Grounded full-catalog reaction recommendations

`reaction_method="rrf_grounded"` integrates the selected research pipeline
into the public API. It is now the **default reaction method**: when
`annotate="reactions"`/`"both"` (or `entity_type="reaction"`) is requested
without `reaction_method`, reactions use this grounded RRF path. The default
annotation scope is unchanged (`annotate="species"`), and species-only calls
neither load reaction resources nor emit reaction warnings.
`method="direct"`/`"rag"` continues to control species retrieval only; the
species `"rag"` embedding search is unrelated to this reaction method.
The rule-based reaction method is deprecated but remains available with an
explicit `reaction_method="rulebased"`; see [migration](#migration-from-the-rule-based-default).

An omitted `llm_model` means `gpt-4o-mini` for species-only and rule-based
paths; it means `gpt-6.1-terra` whenever the grounded path runs, including the
species stage of `annotate="both"`. Pass the model explicitly in saved
examples and execution plans.

## Local resources

The selected encoder ZIP is available on the existing
[MODEL2507280001 reaction review release](https://github.com/sys-bio/AAAIM/releases/tag/model2507280001-reaction-review).
Download it explicitly (no API inference is involved):

```bash
gh release download model2507280001-reaction-review --repo sys-bio/AAAIM \
  --pattern aaaim-phase3b-selected-epoch1-inference.zip --dir _rrf_grounded_work
```

The frozen catalog is tracked at `data/kegg/kegg_reaction_features.lzma` in the
repository. The [restore instructions](../benchmark/dist/RESTORE_phase3b-selected-epoch1.md)
also record archive verification details. No new release/tag is required.
The runtime never downloads models or reads benchmark populations, labels,
judgments or frozen rankings. It uses the local catalog, extracted
inference resources, and the repository's existing ChEBI labels and
ChEBI-to-KEGG compound map. From the repository root:

```python
from core.reaction.retrieval import install_resources

install_resources("_rrf_grounded_work/aaaim-phase3b-selected-epoch1-inference.zip",
                  "_rrf_grounded_work/encoder")
```

Installation refuses an existing destination. It checks the archive's SHA-256,
extracts only flat file names, and verifies the pinned manifest and every
payload hash. Model loading verifies the manifest and all eleven files again,
rejecting extra files. Catalog bytes are verified before trusted deserialization.
Catalog SHA-256 is
`00acb4de1bbfb1ddae0298a09d218f93eb22241844179439ff34a2912fba046c`;
archive SHA-256 is
`3412a3fa546347d8209ab62ca7ef55fb490e148b5f90c25cf33616328a0d0f53`.
The manifest pins model weights, architecture, tokenizer and tokenizer settings;
it identifies the selected epoch-1 weights, not the original pretrained model.

The installed environment must provide the repository dependencies, including
PyTorch and Transformers. The small CPU verification passed with PyTorch
`2.13.0+cpu`, Transformers `5.16.1`, and NumPy `2.2.2`. The archive contains
`requirements-inference.txt` and the original environment record. No dependency
installation occurs during annotation. Model loading uses `local_files_only=True`.

CPU is the default. CUDA is explicit and fails clearly when unavailable. The
full 12,312-document embedding matrix is computed locally once per cached
retriever instance; constructing it can be slow on CPU. Models/tokenizers are
cached separately, with bounded in-process caches. There is no implicit disk
embedding cache or cross-process cache. CPU float32 and CUDA float16 autocast
follow the selected encoder implementation; numerical near ties can differ
across devices, libraries and batch sizes. Actual ranks/settings are provenance.

## Public usage

```python
from core import annotate_model, RetrievalResources

resources = RetrievalResources(
    catalog_path="data/kegg/kegg_reaction_features.lzma",
    encoder_dir="_rrf_grounded_work/encoder",
    device="cpu",
)
result = annotate_model(
    "unseen_model.xml",
    annotate="reactions",               # reaction_method defaults to "rrf_grounded"
    reaction_resources=resources,
    llm_model="gpt-6.1-terra",
    reaction_reasoning_effort="low",
    max_completion_tokens=2048,
    dry_run=True,                       # retrieval and request preparation only
    save_to="_rrf_grounded_work/unseen",
)
print(result.reaction_recommendations_df[["id", "status", "annotation"]])
print(result.metrics["coverage"])
```

Passing `reaction_method="rrf_grounded"` explicitly behaves identically.

Missing or invalid `reaction_resources` do not raise and never fall back to
rule-based matching. Every enumerable reaction is reported with
`status="resource_error"` and an `error` message naming the required
`RetrievalResources(catalog_path=..., encoder_dir=...)`, the
`install_resources` helper and this page; the same message is logged at
error level. In `annotate="both"` mode resources are validated before the
species stage, so a resource problem also skips potentially paid species
inference (`species_stage.status="skipped_resource_error"`).

The [command-line example](../examples/grounded_reactions.py) always performs
a dry-run and accepts any local SBML plus an optional species CSV.

Pass `species_recommendations_df=frame` or a CSV path for reaction-only handoff.
With no table, source SBML CVTerms are used. `annotate="both"` runs the normal
species workflow first and hands the **complete** table to reaction retrieval,
including direct KEGG compounds and uncertainty fields. `predict_qualifiers=True`
enables upstream's separate identity-support/qualifier stages. Its `effort`
remains independent of `reaction_reasoning_effort`.

Combined `dry_run=True` deliberately skips species inference: it uses the
supplied table or SBML and records `species_stage.status="skipped_dry_run"`.
It previews existing evidence, not hypothetical future species predictions.
Dry-run guarantees no provider calls, including the species stage. Removing
`dry_run` is a live API operation; the present integration task did not execute
or authorize it. The ordinary public API is not Luna's persistent spending
runner: it has no cross-invocation purchase ledger, budget cap or automatic
response reuse. Use her separately frozen, guarded runner for her prepared run.

The grounded path retains every SBML Reaction in its results. By default,
a reaction with an empty side or a case-insensitive `biomass` substring in its
ID, name, or a reactant or product species ID or name is recorded as
`exchange_skipped` before query construction. The audit reports
`empty_reactants`, `empty_products`, or `biomass` as the exclusion reason.
The substring rule can exclude genuine biochemical reactions whose metadata
mentions biomass. Modifiers and unrelated species are outside the check.
Set `include_exchange_reactions=True` to bypass both exclusion checks.
The selector handles artificial placeholders such as Degrade using its
abstention instruction. Two-sided reactions without
compound IDs are still eligible. The grounded path
does not use `max_entities` to trim reaction coverage (`max_entities` still
limits the species stage in combined mode). `top_k`, `n_return`, `message` and
EM/ontology options retain their species/baseline meanings; grounded reactions
always use Top-10 evidence and one selection/abstention, with the frozen prompt.
SBML Level 2/3 reaction elements,
including FBC models, are supported; qualitative transitions are not reaction
elements. Invalid/unparseable SBML raises an input error because reaction
coverage cannot be enumerated. A bad species table yields `input_error` records
for eligible reactions and retains skipped rows, without retrieving or calling
a provider.

## Reaction-local evidence for retrieval

See the [Phase 3E verification archive](https://github.com/janisshin/AAAIM/tree/b2182bfc73a191d51f4bccfd0a13f5cf1e3bba15/benchmark/phase3e) for the research record.

Grounded reaction annotation uses two query representations without literal
ChEBI accessions. Both retain the equation, stoichiometry, reversibility,
participant names and identifiers, and admissible direct KEGG compound IDs.
BM25 also receives admissible mapped KEGG compounds and eligible reaction-local
EC numbers (P1). The Phase 3B epoch-1 bi-encoder uses compact participant
descriptions (Q2), with admissible canonical names beside the original names.
Mapped compounds and EC suffixes are specific to BM25.

ChEBI annotations remain available internally for chemical identity resolution,
canonical names, compound mapping and audit provenance. Canonical names use admissible whole-species identities under the
[species evidence contract](reaction_species_contract.md). Direct KEGG
compound IDs and other baseline evidence remain in both queries. Ambiguous
mapped alternatives and conflicting evidence are recorded in the sidecar.
Exact one-to-one mappings may add a compound identifier when the baseline
has none. A canonical label that repeats the input name is omitted. If
an addition is unavailable, that part uses the original evidence.
Missing label and compound-map files independently leave their respective
additions empty. The dense encoder uses at most 256 WordPiece tokens
including its two special tokens, with right truncation. Long Q2
queries can still lose information at that limit.

P1 accepts complete EC numbers from reaction EC
CVTerms, explicitly EC-marked reaction names or identifiers, and attached
enzyme variables or modifiers with EC CVTerms. Claims carry their source and
syntax status in the evidence sidecar. RRF combines each component's first 100
ranks and supplies the same ten ordered candidate records to the selector.
TARGET retains the original reaction context and direct KEGG compound IDs,
adds admissible canonical names and eligible reaction-local EC claims, and
omits literal ChEBI accessions and newly mapped KEGG compound IDs. The EC
claims identify their source and structural association, with historical
provenance marked as unverified. These claims are supporting evidence.
Modifier status alone does not establish catalysis, and EC agreement is not
required for selection.

The `query_enrichment` evidence field records both queries and serializer
versions, chemical resource hashes, participant roles and compartments,
mapping alternatives, and EC claims. The sidecar records a retrieval query
digest and a separate complete provider request digest. Request identity
includes the finalized TARGET, system instructions, candidate order, scores,
component ranks, model and generation settings. The sidecar also preserves the
original equation/participant serialization for audit. The public options and
supported provider interface retain their existing behavior.

The transitional `RetrievalResources(query_enrichment=...)` argument
was removed. Drop it from calls. Historical Phase 3D.6 and Phase 3D.7a
experiments can be replayed from their pinned source commits. Their
frozen candidate lists apply to those historical queries.

## Migration from the rule-based default

Earlier versions used rule-based KEGG matching plus LLM ranking whenever
reactions were requested without `reaction_method`. Those calls now enter the
grounded path:

| Call | Before | Now |
| --- | --- | --- |
| `annotate="species"` (default) | species only | unchanged |
| `annotate="reactions"`/`"both"` or `entity_type="reaction"`, no `reaction_method` | rule-based | `rrf_grounded` |
| `reaction_method="rrf_grounded"` | grounded | unchanged |
| `reaction_method="rulebased"` | rule-based | rule-based + `DeprecationWarning` |
| `method="rulebased"`, no `reaction_method` (legacy alias) | rule-based | rule-based + `DeprecationWarning` |

If you previously omitted `reaction_method`:

- Install the local resources above and pass `reaction_resources`. Without
  them each reaction returns `resource_error`; nothing falls back silently.
- An omitted `llm_model` now means `gpt-6.1-terra` for reactions and for the
  species stage of `annotate="both"` (previously `gpt-4o-mini`). Without
  `dry_run`, up to one provider request is made per SBML reaction, with no
  cross-invocation spending cap, ledger or response cache (see above). Pass
  `llm_model`, `max_completion_tokens` and `dry_run=True` explicitly to preview
  before any live run.
- The output contract differs: one selection or abstention per reaction with
  `status`, sidecar evidence/metrics files, and `.revise()` disabled;
  `n_return`, EM and ontology options do not apply to grounded reactions.
  Use `write_reaction_annotations` to write reviewed selections.
- To keep the previous behavior, pass `reaction_method="rulebased"`.

The rule-based reaction method is deprecated, not removed. No removal date or
version is set. Selecting it emits a standard `DeprecationWarning` attributed
to the calling line; nested public wrappers warn once per call, and imports,
species-only calls and species `method` settings do not warn. Python shows
`DeprecationWarning` by default for code run as `__main__` (scripts and
notebooks); for library code or test runs enable it with
`python -W default::DeprecationWarning` or `warnings.simplefilter("default", DeprecationWarning)`.
The direct entry point `core.reaction.annotation_workflow.run_kegg_annotation_workflow_rulebased`
warns the same way. Rule-based reaction **curation** (`curate_model` with
`entity_type="reaction"`) has no grounded replacement and is not deprecated;
the lower-level matching/scoring helpers it shares also do not warn.

## Evidence and response contract

The [species evidence contract](reaction_species_contract.md) defines supported,
unresolved, missing, legacy, tied, conflicting and component evidence. Names
survive unusable IDs. Identifier presence does not establish correctness.
Unresolved candidates and complex components remain in the sidecar audit but
do not become whole-species compound mappings.
An eligible whole-species `is` mapping survives the same URI under `hasPart`,
another non-identity qualifier, or a component row. Only conflicting
whole-species identity assertions can veto it. Row provenance distinguishes
pre-conflict `eligible` from final `included`/`usable` and records exclusion
reasons; different qualifiers alone are not identity conflicts.

Queries use the selected target-local equation/participant template, including
stoichiometry and names, with KEGG reaction accessions redacted. Reaction names
are display-only. Catalog documents use the selected six-field template and
biochemical regex tokenizer. BM25 uses `k1=1.2`, `b=.75`; the selected encoder
uses CLS pooling, L2 normalization, max length 256 and normalized inner product.
Both components search the full catalog and contribute their Top-100 equally
to RRF with `k=60`. Ties resolve by ascending KEGG ID; omitted IDs have zero
contribution and form the ascending zero-score tail. The model sees Top-10
records with candidate IDs, readable fields, ranks and scores. Operational
hashes, paths, species status records and resource provenance stay in sidecars.

Responses use strict `GroundedAnnotation` JSON schema, followed by semantic
checking of identifiers, ranks, citations, selection/abstention consistency,
and a nonempty summary. All technical failures have `biological_abstain=None`.
When abstaining, the selector must set `abstain=true`, use null for
`predicted_kegg_id` and `selected_evidence_rank`, return an empty
`supporting_evidence_ids` list, and supply a nonempty reason and summary.
Selections must cite the offered candidate and its exact rank. The explicit
instruction restates the existing validator contract. The selector is
also instructed to abstain on artificial sinks, demand, exchange and
bookkeeping reactions that lack a specific biochemical transformation.

| Status | Meaning |
| --- | --- |
| `planned` | Dry-run request prepared; no biological answer |
| `exchange_skipped` | Empty reactant or product side or matching biomass metadata. No retrieval, provider call, or new annotation. |
| `selected` | Valid selection from supplied evidence; correctness not established |
| `abstained` | Valid biological/evidence abstention |
| `input_error`, `resource_error`, `input_resource_error` | Input, resource or retrieval construction failure |
| `provider_error` | Provider/transport failure or unexpected response model/status |
| `incomplete` | Truncated/incomplete provider response, possibly with no visible answer |
| `empty_response`, `refusal`, `schema_invalid`, `evidence_noncompliant` | Distinct unsuccessful answer outcomes |

The default 2,048 output tokens cover both reasoning and visible structured
output. Incompleteness is checked before JSON parsing. There are no automatic
retries, repairs or fallback methods in grounded reaction inference. Combined
species inference retains upstream's normal retry policy. GPT-6.1 Terra support is based on current
[official model documentation](https://developers.openai.com/api/docs/models/gpt-6.1-terra),
[Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs)
and [reasoning/output-limit semantics](https://developers.openai.com/api/docs/guides/reasoning),
plus local SDK serialization and mocked transport checks. No actual GPT-6.1
response was generated or empirically validated here. Identical requests alone
do not guarantee identical hosted behavior across time or provider versions.

The result is the usual `AnnotationResult`, supporting tuple unpacking.
It adds `reaction_evidence` (queries, evidence, complete requests, hashes,
response/status and provenance). CSV rows contain coverage/status and selections.
`<prefix>_reaction_evidence.jsonl` and `<prefix>_reaction_metrics.json` contain the
full audit and token usage, including reasoning-token details when reported.
Combined species usage is retained separately under `metrics['species_stage']`.
Generated reports and `_rrf_grounded_work/` resources are ignored by Git.
Generic species `.revise()` is blocked for these results because it would bypass
the grounded schema and evidence checks.

## Explicit SBML writing

```python
from core import write_reaction_annotations

reviewed = result.reaction_recommendations_df.copy()
# After reviewing actual successful selections, approve the intended rows:
reviewed.loc[reviewed.id.isin(["my_reaction"]) & reviewed.status.eq("selected"),
             "update_annotation"] = "add"
write_reaction_annotations("unseen_model.xml", reviewed, "reviewed_model.xml")
```

Annotation never writes SBML automatically. This additive writer requires
`selected` status plus explicit `add`, validates reaction IDs/KEGG IDs, targets
`model.getReaction`, and uses `bqbiol:is`. It preserves existing CVTerms and
meta IDs, creates a unique meta ID if needed, rejects species/component
qualifiers and source-path overwrite, and refuses an existing output file.
If the same reaction URI already occurs under another qualifier, the explicit
writer adds the reviewed `is` relationship while retaining the other CVTerms,
including model qualifiers. Repeated writes do not duplicate the identity.
Upstream's species writer and identity/qualifier workflow remain unchanged.

## Local evidence and remaining work

See [verification and compatibility](rrf_grounded_verification.md). This is
public API integration of completed research components, not a new accuracy
experiment. Real inference on unseen models and biological review remain
pending. The completed human audit is not reopened. Phase 5 remains paused;
the held-out test remains sealed. The feature branch is proposed for review;
PR creation does not mean the functionality is merged or Luna's request is complete.

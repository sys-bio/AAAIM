# Public API change

`RetrievalResources` takes the catalog path, encoder directory, device and
batch size. The transitional `query_enrichment` constructor argument
has been removed. Calls that supplied it should remove the argument.
The selected P1/Q2 path runs automatically for reaction-only and combined
grounded annotation with either native SBML evidence or an accepted
species table. Combined dry-run still previews the provided evidence
without running the species provider. Species-only behavior is unchanged.

The `AnnotationResult`, reaction CSV and provider schema retain their
existing shapes. The JSONL sidecar identifies the version and text of
both retrieval queries, resource identities, and EC provenance. The
original target context keeps its existing hash and is still the
provider input. The complete request hash continues to include the
ordered candidate evidence.

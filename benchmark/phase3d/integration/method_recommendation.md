# Method recommendation

Take Hybrid B/A forward as the candidate eventual default. In this
validation replay it recovered 17 references from the original Top 10
misses and retained all 923 original hits. It uses the existing ChEBI label
and ChEBI-to-KEGG compound files. Its additional CPU time was about 1.9 ms
per reaction in the batched comparison.

Retain Hybrid BC/A as opt-in for reviewed model-local EC evidence. It
retrieved 950/969 validation references and 15/15 May–Sershen references
at rank one and rank ten. The validation set's EC provenance is uncertain,
and the EC path lost two original baseline hits. Its result calls for an
independent assessment of EC origin before general adoption.

Keep baseline as the public default through review. Before adopting Hybrid
B/A, run a separately authorized, frozen paired evaluation of grounded
selection and abstention. Review its exact request plan and cost before
execution, then decide whether to adopt the configuration and freeze the
final evaluation. The current offline results measure retrieval.
[Evaluation proposal](downstream_evaluation_proposal.md)

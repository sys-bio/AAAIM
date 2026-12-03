# Human UniProt reference comparison

This comparison holds the current AAAIM species code, GPT-5 mini model,
BioModels 6 November 2025 curated snapshot, gold labels, and evaluation settings
constant. The only changed input is the direct-search human UniProt reference.

## Two arms

1. `baseline`: the repository's frozen `data/uniprot/*tax9606.lzma` files.
2. `alias_enriched`: the files in `data/uniprot/human_alias_enriched/`.

The enriched files contain the same 20,420 UniProt accession records, original
name order, and byte-identical label file. They append names from the saved
August 2025 Swiss-Prot XML and the existing NCBI Gene name snapshot, using
explicit UniProt GeneID cross-references. The build found **0 missing protein
names** in the baseline and added **28,988 gene-derived aliases**. The
`manifest.json` records the source and output checksums. No new accession or
gold ID is introduced.

## Run

Use the project's Python 3.12 `aaaim` environment and an `OPENAI_API_KEY`.
From the AAAIM repository root, call `evaluate_models_in_folder` directly
for each arm. Keep every argument the same except the output names and
`uniprot_reference_dir`:

```python
from datetime import datetime
from pathlib import Path
from utils.evaluation import evaluate_models_in_folder, print_evaluation_results

stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
root = Path("/Users/luna/Desktop/CRBM/AMAS_proj/AAAIM")
model_dir = "/Users/luna/Desktop/CRBM/AMAS_proj/Models/BioModels_251106"
output_dir = str(root / "tests/results" / f"human_uniprot_reference_{stamp}") + "/"
alias_dir = str(root / "data/uniprot/human_alias_enriched")

baseline_df = evaluate_models_in_folder(
    model_dir=model_dir,
    num_models="all",
    llm_model="gpt-5-mini-2025-08-07",
    method="direct",
    top_k=10,
    n_return=3,
    max_entities=None,
    entity_type="protein",
    database="uniprot",
    model_type="default",
    save_llm_results=True,
    save_llm_results_folder=f"gpt-5-mini-2025-08-07/protein/{stamp}_baseline",
    output_dir=output_dir,
    output_file="human_uniprot_baseline.csv",
    start_at=1,
    verbose=False,
    tax_id=9606,
    tax_dict_file=None,
    bqbiol_qualifiers=None,
    chunk_size=50,
    max_try=1,
    rate_limit_rpm=10,
    context=True,
    validation=True,
    source_fidelity=False,
    max_completion_tokens=None,
    message="",
    uniprot_reference_dir=None,
    context_ranking=False,
    force_ranking=False,
    ranking_chunk_size=50,
)

alias_df = evaluate_models_in_folder(
    model_dir=model_dir,
    num_models="all",
    llm_model="gpt-5-mini-2025-08-07",
    method="direct",
    top_k=10,
    n_return=3,
    max_entities=None,
    entity_type="protein",
    database="uniprot",
    model_type="default",
    save_llm_results=True,
    save_llm_results_folder=f"gpt-5-mini-2025-08-07/protein/{stamp}_alias_enriched",
    output_dir=output_dir,
    output_file="human_uniprot_alias_enriched.csv",
    start_at=1,
    verbose=False,
    tax_id=9606,
    tax_dict_file=None,
    bqbiol_qualifiers=None,
    chunk_size=50,
    max_try=1,
    rate_limit_rpm=10,
    context=True,
    validation=True,
    source_fidelity=False,
    max_completion_tokens=None,
    message="",
    uniprot_reference_dir=alias_dir,
    context_ranking=False,
    force_ranking=False,
    ranking_chunk_size=50,
)

for filename in ("human_uniprot_baseline.csv", "human_uniprot_alias_enriched.csv"):
    csv_path = output_dir + filename
    print_evaluation_results(csv_path, bqbiol_qualifiers=["is", "isVersionOf"])
    print_evaluation_results(csv_path, bqbiol_qualifiers=["hasPart"])
```

Each arm uses direct retrieval with `top_k=10`, final LLM ranking with
`n_return=3`, `validation=True`, `entity_type="protein"`, and `tax_id=9606`.
Reaction-aware ranking and forced ranking retain their default `False` values.
Both name normalization and final ranking use batches of at most 50 species.
The evaluator scores existing human UniProt annotations, including the
manuscript's `is`/`isVersionOf` and `hasPart` cohorts, rather than every species
in all 1,075 files. Each call writes its full per-species CSV and configuration.

This protocol differs from the manuscript's older direct top-10 condition,
which skipped final LLM ranking and validation. Since GPT-5 mini may vary
between calls, differences between the two full runs are estimates of the
reference effect; inspect changed species and consider repeats before claiming
a small gain. Cross-database route suggestions are only relevant in `auto`
type mode, and the `match_score` change affects proposed update actions, not
the scored UniProt ID predictions in this forced-protein evaluation.

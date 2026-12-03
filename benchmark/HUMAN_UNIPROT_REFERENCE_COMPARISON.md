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
From the AAAIM repository root:

```bash
/opt/miniconda3/envs/aaaim/bin/python benchmark/scripts/run_human_uniprot_reference_comparison.py --arm both
```

Or run the arms separately in Python, with a shared new output directory:

```python
from pathlib import Path
from benchmark.scripts.run_human_uniprot_reference_comparison import (
    run_baseline, run_alias_enriched, compare_results,
)

out = Path("tests/results/human_uniprot_reference_my_run")
baseline_csv = run_baseline(out)
alias_csv = run_alias_enriched(out)
summary = compare_results(baseline_csv, alias_csv, out / "comparison.json")
```

Each arm uses direct retrieval with `top_k=10`, final LLM ranking with
`n_return=3`, `validation=True`, `entity_type="protein"`, and `tax_id=9606`.
Reaction-aware ranking and forced ranking retain their default `False` values.
The evaluator scores existing human UniProt annotations, including the
manuscript's `is`/`isVersionOf` and `hasPart` cohorts, rather than every species
in all 1,075 files. It prints both cohort summaries and writes the full
per-species CSV and `comparison.json`.

This protocol differs from the manuscript's older direct top-10 condition,
which skipped final LLM ranking and validation. Since GPT-5 mini may vary
between calls, differences between the two full runs are estimates of the
reference effect; inspect changed species and consider repeats before claiming
a small gain. Cross-database route suggestions are only relevant in `auto`
type mode, and the `match_score` change affects proposed update actions, not
the scored UniProt ID predictions in this forced-protein evaluation.

"""Run paired GPT-5-mini human protein evaluations against frozen references.

Use the same curated BioModels XML set, prompt settings, accession universe,
and gold labels in both arms. The only reference change is retrieval aliases.

    python benchmark/scripts/run_human_uniprot_reference_comparison.py --arm both
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.evaluation import evaluate_models_in_folder, print_evaluation_results


MODEL_DIR = ROOT.parent / "Models" / "BioModels_251106"
ENRICHED_REFERENCE = ROOT / "data" / "uniprot" / "human_alias_enriched"


def _run_arm(name: str, output_dir: Path, model_dir: Path = MODEL_DIR,
             llm_model: str = "gpt-5-mini-2025-08-07") -> Path:
    if name not in {"baseline", "alias_enriched"}:
        raise ValueError(f"Unknown arm: {name}")
    output_dir = Path(output_dir)
    reference_dir = ENRICHED_REFERENCE if name == "alias_enriched" else None
    if reference_dir and not (reference_dir / "manifest.json").is_file():
        raise FileNotFoundError(
            f"Build the human alias reference first: {reference_dir}"
        )
    if reference_dir:
        required = [
            reference_dir / f"{stem}_tax9606.lzma"
            for stem in ("names2uniprot", "uniprot2names", "uniprot2label")
        ]
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing UniProt reference files: {missing}")
    output_file = f"human_uniprot_{name}_gpt5mini_direct_k10_rank3_validated.csv"
    if (output_dir / output_file).exists():
        raise FileExistsError(f"Use a new output directory: {output_dir / output_file}")
    evaluate_models_in_folder(
        model_dir=str(model_dir),
        num_models="all",
        llm_model=llm_model,
        method="direct",
        top_k=10,
        n_return=3,
        entity_type="protein",
        database="uniprot",
        tax_id=9606,
        context=True,
        validation=True,
        source_fidelity=False,
        save_llm_results=True,
        save_llm_results_folder=f"{llm_model}/protein/{output_dir.name}_{name}",
        output_dir=str(output_dir) + "/",
        output_file=output_file,
        start_at=1,
        uniprot_reference_dir=str(reference_dir) if reference_dir else None,
    )
    csv_path = output_dir / output_file
    if not csv_path.is_file():
        raise RuntimeError(f"No evaluation CSV was produced for {name}")
    for qualifiers in (["is", "isVersionOf"], ["hasPart"]):
        print(f"\n{name}: qualifiers {qualifiers}")
        print_evaluation_results(str(csv_path), bqbiol_qualifiers=qualifiers)
    return csv_path


def run_baseline(output_dir: Path, model_dir: Path = MODEL_DIR,
                 llm_model: str = "gpt-5-mini-2025-08-07") -> Path:
    """Current AAAIM workflow with the frozen, unmodified human UniProt names."""
    return _run_arm("baseline", output_dir, model_dir, llm_model)


def run_alias_enriched(output_dir: Path, model_dir: Path = MODEL_DIR,
                       llm_model: str = "gpt-5-mini-2025-08-07") -> Path:
    """Identical workflow with additional human UniProt retrieval aliases."""
    return _run_arm("alias_enriched", output_dir, model_dir, llm_model)


def _cohort(df: pd.DataFrame, allowed: set[str]) -> pd.DataFrame:
    def included(value) -> bool:
        qualifiers = [part.strip() for part in str(value).split(",")]
        return bool(qualifiers) and all(q in allowed for q in qualifiers)
    return df[df["qualifier"].fillna("").map(included)].copy()


def compare_results(baseline_csv: Path, alias_csv: Path,
                    summary_file: Path | None = None) -> dict:
    """Summarize both manuscript cohorts, including a matched-species delta."""
    base = pd.read_csv(baseline_csv)
    alias = pd.read_csv(alias_csv)
    result = {}
    for name, allowed in (
        ("single_protein", {"is", "isVersionOf"}),
        ("has_part", {"hasPart"}),
    ):
        left = _cohort(base, allowed)
        right = _cohort(alias, allowed)
        keys = ["model", "species_id"]
        if left.duplicated(keys).any() or right.duplicated(keys).any():
            raise ValueError(f"Duplicate model/species rows in {name}")
        paired = left.merge(right, on=keys, suffixes=("_baseline", "_alias"),
                            how="inner", validate="one_to_one")
        result[name] = {
            "baseline_models": int(left["model"].nunique()),
            "baseline_species": len(left),
            "alias_models": int(right["model"].nunique()),
            "alias_species": len(right),
            "paired_species": len(paired),
            "baseline_mean_recall_exact": float(left["recall_exact"].mean()),
            "baseline_mean_precision_exact": float(left["precision_exact"].mean()),
            "alias_mean_recall_exact": float(right["recall_exact"].mean()),
            "alias_mean_precision_exact": float(right["precision_exact"].mean()),
            "paired_mean_recall_delta": float((
                paired["recall_exact_alias"] - paired["recall_exact_baseline"]
            ).mean()),
            "paired_mean_precision_delta": float((
                paired["precision_exact_alias"] - paired["precision_exact_baseline"]
            ).mean()),
            "paired_accuracy_gain_count": int((
                (paired["accuracy_baseline"] == 0) & (paired["accuracy_alias"] == 1)
            ).sum()),
            "paired_accuracy_loss_count": int((
                (paired["accuracy_baseline"] == 1) & (paired["accuracy_alias"] == 0)
            ).sum()),
        }
    if summary_file is not None:
        Path(summary_file).write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("baseline", "alias_enriched", "both"),
                        default="both")
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "tests" / "results" /
                        f"human_uniprot_reference_{datetime.now():%Y%m%d_%H%M%S}")
    parser.add_argument("--llm-model", default="gpt-5-mini-2025-08-07")
    args = parser.parse_args()
    paths = {}
    if args.arm in {"baseline", "both"}:
        paths["baseline"] = run_baseline(args.output_dir, args.model_dir,
                                         args.llm_model)
    if args.arm in {"alias_enriched", "both"}:
        paths["alias_enriched"] = run_alias_enriched(args.output_dir,
                                                    args.model_dir, args.llm_model)
    if args.arm == "both":
        summary_file = args.output_dir / "comparison.json"
        print(json.dumps(compare_results(paths["baseline"],
                                         paths["alias_enriched"], summary_file), indent=2))
        print(f"Comparison saved to {summary_file}")


if __name__ == "__main__":
    main()

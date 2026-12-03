"""The direct UniProt evaluator can compare references in one Python process."""

import lzma
import pickle
from pathlib import Path
import pandas as pd
import pytest

from core import database_search
from utils import evaluation


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with lzma.open(path, "wb") as handle:
        pickle.dump(value, handle)


def test_human_reference_override_is_isolated_from_default_cache(tmp_path, monkeypatch):
    base = tmp_path / "data"
    default = base / "uniprot"
    enriched = tmp_path / "enriched"
    _write(default / "names2uniprot_tax9606.lzma", {"baseline": ["P1"]})
    _write(default / "uniprot2label_tax9606.lzma", {"P1": "ONE"})
    _write(default / "uniprot2names_tax9606.lzma", {"P1": ["baseline"]})
    _write(enriched / "names2uniprot_tax9606.lzma",
           {"baseline": ["P1"], "new alias": ["P1"]})
    _write(enriched / "uniprot2label_tax9606.lzma", {"P1": "ONE"})
    _write(enriched / "uniprot2names_tax9606.lzma", {"P1": ["baseline", "new alias"]})
    monkeypatch.setattr(database_search, "get_data_dir", lambda: base)
    monkeypatch.setattr(database_search.load_uniprot_names_dict, "_cache", {}, raising=False)
    monkeypatch.setattr(database_search.load_uniprot_label_dict, "_cache", {}, raising=False)
    monkeypatch.setattr(database_search._load_uniprot_entry_names, "_cache", {}, raising=False)
    monkeypatch.setattr(database_search, "_NORMALIZED_TAXON_NAMES_CACHE", {})

    def retrieve():
        return database_search.get_species_recommendations_direct(
            ["s"], {"s": ["new alias"]}, database="uniprot", tax_id=9606, top_k=1
        )[0].candidates

    assert retrieve() == []
    with database_search.use_uniprot_reference_dir(str(enriched)):
        assert retrieve() == ["P1"]
        assert database_search._load_uniprot_entry_names("9606")["P1"][-1] == "new alias"
    assert retrieve() == []


def test_missing_reference_override_fails_loudly(tmp_path):
    missing = tmp_path / "absent"
    try:
        with database_search.use_uniprot_reference_dir(str(missing)):
            pass
    except FileNotFoundError as exc:
        assert str(missing) in str(exc)
    else:
        raise AssertionError("Missing alternate reference was accepted")


def test_frozen_human_reference_has_only_alias_additions():
    base = Path(__file__).resolve().parents[1] / "data" / "uniprot"
    enriched = base / "human_alias_enriched"
    with lzma.open(base / "names2uniprot_tax9606.lzma", "rb") as handle:
        original_names = pickle.load(handle)
    with lzma.open(enriched / "names2uniprot_tax9606.lzma", "rb") as handle:
        augmented_names = pickle.load(handle)
    with lzma.open(base / "uniprot2names_tax9606.lzma", "rb") as handle:
        original_entries = pickle.load(handle)
    with lzma.open(enriched / "uniprot2names_tax9606.lzma", "rb") as handle:
        augmented_entries = pickle.load(handle)

    assert (base / "uniprot2label_tax9606.lzma").read_bytes() == (
        enriched / "uniprot2label_tax9606.lzma"
    ).read_bytes()
    assert original_entries.keys() == augmented_entries.keys()
    assert all(augmented_entries[k][:len(v)] == v for k, v in original_entries.items())
    assert all(augmented_names[k][:len(v)] == v for k, v in original_names.items())
    assert "TRP53" not in original_entries["P04637"]
    assert "TRP53" in augmented_entries["P04637"]
    assert "P04637" in augmented_names["trp53"]


def test_evaluate_single_model_passes_reference_to_annotation(tmp_path, monkeypatch):
    reference_dir = tmp_path / "reference"
    _write(reference_dir / "names2uniprot_tax9606.lzma", {"new alias": ["P1"]})
    _write(reference_dir / "uniprot2label_tax9606.lzma", {"P1": "ONE"})
    _write(reference_dir / "uniprot2names_tax9606.lzma", {"P1": ["new alias"]})
    monkeypatch.setattr(evaluation, "_gold_annotations",
                        lambda *_args: ({"s": ["P1"]}, {"s": {"P1": "is"}}))
    monkeypatch.setattr(database_search.load_uniprot_names_dict, "_cache", {}, raising=False)

    def fake_annotate(_model_file, **_kwargs):
        assert database_search.load_uniprot_names_dict(9606)["new alias"] == ["P1"]
        assert _kwargs["context_ranking"] is True
        assert _kwargs["force_ranking"] is True
        assert _kwargs["ranking_chunk_size"] == 7
        return pd.DataFrame(), {}

    monkeypatch.setattr(evaluation, "annotate_model", fake_annotate)
    monkeypatch.setattr(evaluation, "evaluation_frame_from_annotations",
                        lambda *_args, **_kwargs: pd.DataFrame({"checked": [True]}))

    result = evaluation.evaluate_single_model(
        str(tmp_path / "m.xml"), entity_type="protein", database="uniprot",
        tax_id=9606, output_dir=str(tmp_path), verbose=False,
        uniprot_reference_dir=str(reference_dir),
        context_ranking=True, force_ranking=True, ranking_chunk_size=7,
    )
    assert result["checked"].tolist() == [True]


def test_folder_evaluator_checks_reference_files_before_batch(tmp_path):
    with pytest.raises(FileNotFoundError, match="Missing UniProt reference files"):
        evaluation.evaluate_models_in_folder(
            model_dir=str(tmp_path), entity_type="protein", database="uniprot",
            tax_id=9606, uniprot_reference_dir=str(tmp_path),
        )


def test_folder_evaluator_forwards_explicit_ranking_settings(tmp_path, monkeypatch):
    (tmp_path / "m.xml").write_text("<sbml/>")

    def fake_evaluate_single_model(**kwargs):
        assert kwargs["context_ranking"] is False
        assert kwargs["force_ranking"] is False
        assert kwargs["ranking_chunk_size"] == 50
        return pd.DataFrame({"model": ["m.xml"], "species_id": ["s"]})

    monkeypatch.setattr(evaluation, "evaluate_single_model", fake_evaluate_single_model)
    result = evaluation.evaluate_models_in_folder(
        model_dir=str(tmp_path), output_dir=str(tmp_path / "results"),
        entity_type="protein", database="uniprot", tax_id=9606,
        save_llm_results=False, rate_limit_rpm=0,
        context_ranking=False, force_ranking=False, ranking_chunk_size=50,
    )
    assert result["species_id"].tolist() == ["s"]

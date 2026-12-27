"""Names with Greek letters, subscripts or superscripts must match the reference."""

import pytest

from core.annotation_workflow import _exact_source_chebi_ids
from core.database_search import get_species_recommendations_direct, remove_symbols


@pytest.mark.parametrize("name, expected", [
    ("beta-D-Glucose 6-phosphate", "betaDGlucose6phosphate"),
    ("β-D-Glucose", "betaDGlucose"),
    ("Δ9-THC", "delta9THC"),
    ("µ-opioid", "muopioid"),  # micro sign, not the Greek letter
    ("CO₂", "CO2"),
    ("Ca²⁺", "Ca2"),
    ("naïve", "naive"),
])
def test_remove_symbols(name, expected):
    assert remove_symbols(name) == expected


@pytest.mark.parametrize("name, ascii_name, chebi_id", [
    ("β-alanine", "beta-alanine", "16958"),
    ("α-D-glucose 1-phosphate", "alpha-D-glucose 1-phosphate", "29042"),
    ("CO₂", "CO2", "16526"),
    ("O₂", "O2", "15379"),
])
def test_chebi_match_is_the_same_as_for_the_ascii_name(name, ascii_name, chebi_id):
    unicode_match, ascii_match = get_species_recommendations_direct(
        ["s1", "s2"], {"s1": [name], "s2": [ascii_name]}, database="chebi"
    )
    assert unicode_match.candidates[0] == chebi_id
    assert unicode_match.candidates == ascii_match.candidates
    assert _exact_source_chebi_ids(name) == _exact_source_chebi_ids(ascii_name)


def test_uniprot_match_uses_the_greek_letter():
    match, = get_species_recommendations_direct(
        ["s1"], {"s1": ["PPARγ"]}, database="uniprot", tax_id="9606"
    )
    assert match.candidate_names == ["PPARG"]

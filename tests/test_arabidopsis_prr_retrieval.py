"""Regression check for Arabidopsis PRR protein name aliases."""

import pytest

from core.database_search import get_species_recommendations_direct


@pytest.mark.parametrize(
    "species_id,names,expected",
    [
        ("cP5", ["PRR5", "PSEUDO-RESPONSE REGULATOR 5"], "Q6LA42"),
        ("cP7", ["PRR7", "PSEUDO-RESPONSE REGULATOR 7"], "Q93WK5"),
        ("cP9", ["PRR9", "PSEUDO-RESPONSE REGULATOR 9"], "Q8L500"),
    ],
)
def test_prr_protein_is_retrieved_from_arabidopsis_reference(species_id, names, expected):
    result = get_species_recommendations_direct(
        [species_id], {species_id: names}, database="uniprot", tax_id="3702", top_k=6
    )[0]

    assert result.candidates[0] == expected
    assert result.candidate_taxa[0] == "3702"

"""Regression coverage for existing identifiers.org species annotations."""

import libsbml
import pytest

from core.annotation_workflow import (
    _collect_existing_annotations,
    _generate_recommendation_table,
)
from core.data_types import Recommendation
from core.model_info import (
    extract_id_and_qualifier_from_annotation,
    extract_id_from_annotation,
    find_species_with_annotations_and_qualifiers,
)
from utils.constants import (
    CHEBI_URI_PATTERNS,
    NCBIGENE_URI_PATTERNS,
    UNIPROT_URI_PATTERNS,
    DatabaseID,
    EntityType,
)


def _qualifier_block(qualifier, *uris):
    resources = "".join(f'<rdf:li rdf:resource="{uri}"/>' for uri in uris)
    return f"<bqbiol:{qualifier}><rdf:Bag>{resources}</rdf:Bag></bqbiol:{qualifier}>"


@pytest.mark.parametrize("scheme", ["http", "https"])
@pytest.mark.parametrize(
    "patterns, identifier, slash, compact, urn",
    [
        (CHEBI_URI_PATTERNS, "17234", "chebi/CHEBI:17234", "CHEBI:17234", "chebi:CHEBI:17234"),
        (NCBIGENE_URI_PATTERNS, "7157", "ncbigene/7157", "ncbigene:7157", "ncbigene:7157"),
        (UNIPROT_URI_PATTERNS, "P04637", "uniprot/P04637", "uniprot:P04637", "uniprot:P04637"),
    ],
    ids=["chebi", "ncbigene", "uniprot"],
)
def test_uri_representations_extract_the_same_identifier(patterns, identifier, slash, compact, urn, scheme):
    origin = f"{scheme}://identifiers.org/"
    uris = [origin + slash, f"urn:miriam:{urn}", origin + compact]
    for uri in uris:
        annotation = _qualifier_block("is", uri)
        assert extract_id_from_annotation(annotation, patterns) == [identifier], uri
        assert extract_id_and_qualifier_from_annotation(annotation, patterns) == ([identifier], ["is"]), uri

    annotation = _qualifier_block("is", *uris)
    assert extract_id_from_annotation(annotation, patterns) == [identifier]
    assert extract_id_and_qualifier_from_annotation(annotation, patterns) == ([identifier], ["is"])


@pytest.mark.parametrize("namespace", ["chebi", "ChEBi"])
def test_compact_chebi_namespace_case(namespace):
    annotation = _qualifier_block("is", f"https://identifiers.org/{namespace}:17234")
    assert extract_id_from_annotation(annotation, CHEBI_URI_PATTERNS) == ["17234"]


def test_compact_annotations_preserve_qualifiers_and_identity_filter():
    annotation = (
        _qualifier_block("is", "https://identifiers.org/CHEBI:17234")
        + _qualifier_block("hasPart", "https://identifiers.org/CHEBI:15377")
        + _qualifier_block("isVersionOf", "https://identifiers.org/CHEBI:15422")
    )
    ids, qualifiers = extract_id_and_qualifier_from_annotation(annotation, CHEBI_URI_PATTERNS)
    assert dict(zip(ids, qualifiers)) == {"17234": "is", "15377": "hasPart", "15422": "isVersionOf"}
    assert extract_id_from_annotation(annotation, CHEBI_URI_PATTERNS, ["is"]) == ["17234"]
    assert extract_id_and_qualifier_from_annotation(
        annotation, CHEBI_URI_PATTERNS, ["is"]
    ) == (["17234"], ["is"])


@pytest.mark.parametrize(
    "patterns, uri",
    [
        (CHEBI_URI_PATTERNS, "https://identifiers.org/CHEBI:17234abc"),
        (CHEBI_URI_PATTERNS, "https://identifiers.org/CHEBI:17234/extra"),
        (NCBIGENE_URI_PATTERNS, "https://identifiers.org/ncbigene:7157.2"),
        (NCBIGENE_URI_PATTERNS, "https://identifiers.org/ncbigene:7157?x=1"),
        (UNIPROT_URI_PATTERNS, "https://identifiers.org/uniprot:P04637-2"),
        (UNIPROT_URI_PATTERNS, "https://identifiers.org/uniprot:"),
        (CHEBI_URI_PATTERNS, "https://identifiers.org/other:17234"),
        (NCBIGENE_URI_PATTERNS, "https://identifiers.org/other:7157"),
        (UNIPROT_URI_PATTERNS, "https://identifiers.org/other:P04637"),
        (CHEBI_URI_PATTERNS, "https://example.org/https://identifiers.org/CHEBI:17234"),
    ],
    ids=[
        "chebi-suffix", "chebi-extra-path", "gene-decimal", "gene-query",
        "uniprot-isoform-suffix", "uniprot-empty", "other-chebi", "other-gene",
        "other-uniprot", "embedded-url",
    ],
)
def test_malformed_compact_uris_and_unrelated_namespaces_do_not_match(patterns, uri):
    annotation = _qualifier_block("is", uri)
    assert extract_id_from_annotation(annotation, patterns) == []
    assert extract_id_and_qualifier_from_annotation(annotation, patterns) == ([], [])


def test_existing_chebi_identity_is_kept_for_both_uri_forms(tmp_path, monkeypatch):
    document = libsbml.SBMLDocument(3, 1)
    model = document.createModel()
    model.setId("model")
    compartment = model.createCompartment()
    compartment.setId("c")
    compartment.setConstant(True)
    uris = {
        "slash": "https://identifiers.org/chebi/CHEBI:17234",
        "compact": "https://identifiers.org/CHEBI:17234",
    }
    for species_id, uri in uris.items():
        species = model.createSpecies()
        species.setId(species_id)
        species.setMetaId(f"meta_{species_id}")
        species.setCompartment("c")
        species.setHasOnlySubstanceUnits(False)
        species.setBoundaryCondition(False)
        species.setConstant(False)
        term = libsbml.CVTerm(libsbml.BIOLOGICAL_QUALIFIER)
        assert term.setBiologicalQualifierType(libsbml.BQB_IS) == libsbml.LIBSBML_OPERATION_SUCCESS
        assert term.addResource(uri) == libsbml.LIBSBML_OPERATION_SUCCESS
        assert species.addCVTerm(term) == libsbml.LIBSBML_OPERATION_SUCCESS

    path = tmp_path / "model.xml"
    assert libsbml.writeSBMLToFile(document, str(path))
    original_bytes = path.read_bytes()
    for uri in uris.values():
        assert uri.encode("ascii") in original_bytes

    database = DatabaseID.CHEBI
    annotations, qualifiers, databases = _collect_existing_annotations(
        str(path), EntityType.CHEMICAL, [database]
    )
    monkeypatch.setattr("core.annotation_workflow.load_chebi_label_dict", lambda: {})
    table = _generate_recommendation_table(
        str(path),
        [
            Recommendation(
                id=species_id, synonyms=[], candidates=["17234"],
                candidate_names=["glucose"], match_score=[1.0],
            )
            for species_id in uris
        ],
        annotations,
        {},
        database=database,
        qualifier_annotations=qualifiers,
        existing_annotation_databases=databases,
    )
    columns = ["annotation", "qualifier", "status", "update_annotation"]
    assert table.set_index("id")[columns].to_dict("index") == {
        species_id: {
            "annotation": "CHEBI:17234", "qualifier": "is",
            "status": "original and predicted", "update_annotation": "keep",
        }
        for species_id in uris
    }
    assert annotations == {species_id: ["17234"] for species_id in uris}
    assert qualifiers == {species_id: {"17234": "is"} for species_id in uris}
    assert databases == {(species_id, "17234"): database.value for species_id in uris}
    assert find_species_with_annotations_and_qualifiers(
        str(path), database.value, ["is"]
    ) == (annotations, qualifiers)
    assert path.read_bytes() == original_bytes

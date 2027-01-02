"""Synthetic SBML policy tests. No catalog, benchmark labels or services."""
import xml.etree.ElementTree as ET

import libsbml
import pytest

from benchmark.phase3d.ec_eligibility.eligibility import (
    POLICIES, eligible, minimal_claims, native_claims, q_claims, raw_cv,
)
from core.reaction.query_enrichment import ECClaim, ReactionContext


@pytest.fixture
def synthetic():
    bio = "http://biomodels.net/biology-qualifiers/"
    model_ns = "http://biomodels.net/model-qualifiers/"
    rdf = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"

    def annotation(uid, claims):
        links = []
        for prefix, qualifier, ec in claims:
            wrapper = f"{dict(b='bqbiol', m='bqmodel', u='u')[prefix]}:{qualifier}"
            item = f'<rdf:li rdf:resource="https://identifiers.org/ec-code/{ec}"/>'
            links.append(f"<{wrapper}><rdf:Bag>{item}</rdf:Bag></{wrapper}>")
        return (f'<annotation><rdf:RDF xmlns:rdf="{rdf}" xmlns:bqbiol="{bio}" xmlns:bqmodel="{model_ns}" '
                f'xmlns:u="https://example.invalid/vocab"><rdf:Description rdf:about="#m_{uid}">'
                + "".join(links) + "</rdf:Description></rdf:RDF></annotation>")

    def species(uid, claims=(), name=""):
        return (f'<species id="{uid}" metaid="m_{uid}" name="{name}" compartment="cell" '
                'hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false">'
                + annotation(uid, claims) + "</species>")

    species_xml = "".join([
        species("s", [("b", "is", "3.3.3.3")]),
        species("product", name="EC 4.4.4.4"),
        species("EC5p5p5p5_tag"),
        species("enzyme", [("b", "hasProperty", "2.2.2.2"), ("b", "is", "1.1.1.1")]),
        species("regulator"),
        species("elsewhere", [("b", "is", "6.6.6.6")]),
    ])
    terms = [("b", "is", "1.1.1.1"), ("b", "isVersionOf", "1.1.1.1"),
             ("b", "hasPart", "1.1.1.2"), ("m", "is", "1.1.1.3"),
             ("u", "unrecognized", "1.1.1.4"), ("b", "is", "1.1.-.-"), ("b", "is", "1.1.x.1")]
    xml = (
        '<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1">'
        '<model id="m"><listOfCompartments><compartment id="cell" constant="true"/></listOfCompartments>'
        f'<listOfSpecies>{species_xml}</listOfSpecies><listOfReactions>'
        '<reaction id="r" metaid="m_r" name="EC 1.1.1.5" reversible="false" fast="false">'
        + annotation("r", terms)
        + '<listOfReactants><speciesReference species="s" constant="true"/>'
        '<speciesReference species="EC5p5p5p5_tag" constant="true"/></listOfReactants>'
        '<listOfProducts><speciesReference species="product" constant="true"/></listOfProducts>'
        '<listOfModifiers><modifierSpeciesReference species="enzyme"/>'
        '<modifierSpeciesReference species="regulator"/></listOfModifiers></reaction>'
        '<reaction id="empty" reversible="false" fast="false"/></listOfReactions></model></sbml>'
    )
    unknown = annotation("r", [("u", "unrecognized", "1.1.1.4")])
    start = unknown.index("<u:unrecognized>")
    end = unknown.index("</u:unrecognized>") + len("</u:unrecognized>")
    doc = libsbml.readSBMLFromString(xml.replace(unknown[start:end], ""))
    elements = {node.get("id"): node for node in ET.fromstring(xml).iter() if node.get("id")}
    return doc, elements


def serialized(claims, policy):
    return ReactionContext(ec_claims=q_claims(claims, policy)).suffixes().get("C", "")


def test_policies_and_native_scope(synthetic):
    doc, elements = synthetic
    model = doc.getModel()
    reaction = model.getReaction("r")
    native = tuple(native_claims(model, reaction))
    extended = (*native, *minimal_claims(model, reaction, elements, native))
    text = {policy: serialized(extended, policy) for policy in POLICIES}
    assert text["P0"] == ""
    assert [c.qualifier for c, f in native if c.ec == "1.1.1.1" and c.source == "reaction_cvterm"] == ["is", "isVersionOf"]
    assert text["P1"].count("EC=1.1.1.1") == 1
    assert "EC=1.1.1.2" in text["P1"] and "EC=1.1.1.2" not in text["P2"]
    assert "EC=2.2.2.2" not in text["P2"] and "EC=2.2.2.2" in text["P3"]
    assert "EC=1.1.1.3" not in text["P2"] and "EC=1.1.1.3" in text["P4"]
    assert "EC=1.1.1.4" not in text["P2"] and "EC=1.1.1.4" in text["P4"]
    assert all("EC=1.1.1.5" in text[p] and "EC=5.5.5.5" in text[p] for p in POLICIES if p != "P0")
    assert "EC=3.3.3.3" not in text["P1"] and "EC=3.3.3.3" in text["P4"]
    assert "EC=4.4.4.4" in text["P4"] and "EC=4.4.4.4" not in text["P1"]
    assert all("6.6.6.6" not in text[p] and "regulator" not in text[p] for p in POLICIES)
    assert all("1.1.-.-" not in text[p] and "1.1.x.1" not in text[p] for p in POLICIES)
    assert {c.syntax for c, _ in extended} == {"complete", "incomplete", "malformed"}
    assert any(f == "model" and q == "is" for _, _, f, q in raw_cv(elements["r"]))
    assert any(f == "unknown" and q == "unrecognized" for _, _, f, q in raw_cv(elements["r"]))
    assert all(serialized(tuple(native_claims(model, model.getReaction("empty"))), p) == "" for p in POLICIES)


@pytest.mark.parametrize("family", ["not_applicable", "absent", "unknown", "model", "biological"])
def test_provenance_gate_and_missing_qualifier(family):
    excluded = ECClaim("1.2.3.4", "reaction_cvterm", "r", "confirmed_target_derived", "urn:miriam:ec-code:1.2.3.4")
    ordinary = ECClaim("1.2.3.4", "reaction_cvterm", "r", "uncertain_provenance", "urn:miriam:ec-code:1.2.3.4")
    assert all(not eligible(excluded, family, p) for p in POLICIES)
    assert eligible(ordinary, family, "P1") and eligible(ordinary, family, "P4")
    assert not eligible(ordinary, family, "P2") and not eligible(ordinary, family, "P3")

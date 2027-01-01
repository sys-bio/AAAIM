"""Offline public API contract tests; provider transport is always blocked/mocked."""
import ast
import importlib.util
import json
import subprocess
import sys
import textwrap
import warnings
from pathlib import Path

import libsbml
import numpy as np
import pandas as pd
import pytest
import httpx

import core.annotation_workflow as workflow
from core import AnnotationResult, annotate_model, write_reaction_annotations
from core.reaction import annotation_workflow as reaction_workflow
from core.reaction import grounded, retrieval
from core.reaction.species_evidence import build_queries, compound_id, load_model, species_evidence

HTTPX_SEND = httpx.Client.send
EXECUTE_PAYLOAD = grounded.execute_payload


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    import httpx
    import socket
    def blocked(*args, **kwargs):
        raise AssertionError("Network forbidden in offline integration tests")
    monkeypatch.setattr(httpx.Client, "send", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)
    monkeypatch.setattr(grounded, "execute_payload", blocked)


@pytest.fixture
def model_file(tmp_path):
    doc = libsbml.SBMLDocument(3, 1)
    model = doc.createModel()
    model.setId("previously_unseen")
    c = model.createCompartment()
    c.setId("cell")
    c.setConstant(True)
    for sid, name in [("a", "ATP"), ("b", "ADP"), ("unmapped", "unknown mixture")]:
        s = model.createSpecies()
        s.setId(sid)
        s.setName(name)
        s.setCompartment("cell")
        s.setBoundaryCondition(False)
        s.setHasOnlySubstanceUnits(False)
        s.setConstant(False)
        s.setMetaId("meta_" + sid)
    for rid, reactants, products in [("first", [("a", 2)], [("b", 1)]),
                                      ("formerly_omitted", [("unmapped", 1)], []),
                                      ("boundary", [], [("a", 1)])]:
        r = model.createReaction()
        r.setId(rid)
        r.setName("Display only R12345")
        r.setReversible(False)
        r.setFast(False)
        for refs, create in [(reactants, r.createReactant), (products, r.createProduct)]:
            for sid, stoich in refs:
                ref = create()
                ref.setSpecies(sid)
                ref.setStoichiometry(stoich)
                ref.setConstant(True)
    path = tmp_path / "unseen.xml"
    libsbml.writeSBMLToFile(doc, str(path))
    return path


class TinyRetriever:
    """Actual runtime BM25/RRF/evidence construction over an arbitrary tiny catalog."""
    provenance = {"resource": "synthetic", "verified_selected_checkpoint": False}
    catalog = {f"R{i:05d}": {"NAME": "ATP" if i == 1 else f"name{i}",
                "DEFINITION": "ATP hydrolysis", "EQUATION": "ATP => ADP"} for i in range(1, 13)}

    def retrieve(self, query, *, dense_query=None):
        docs = [{"kegg_id": kid, "text": retrieval.document_text(kid, fields)} for kid, fields in self.catalog.items()]
        return retrieval.evidence_for(self.catalog, retrieval.BM25(docs).rank(query), list(self.catalog)[::-1])


def valid_answer(abstain=False):
    evidence = TinyRetriever().retrieve("ATP")
    return {"abstain": abstain, "predicted_kegg_id": None if abstain else evidence[0]["kegg_id"],
            "selected_evidence_rank": None if abstain else 1,
            "supporting_evidence_ids": [] if abstain else ["E01"], "confidence": .5,
            "reasoning_summary": "Synthetic evidence judgment", "abstention_reason": "Insufficient evidence" if abstain else None}


def response(answer=None, **overrides):
    return {"status": "completed", "model": "gpt-6.1-terra", "output": [
        {"type": "message", "content": [{"type": "output_text", "text": json.dumps(answer or valid_answer())}]}],
        "usage": {"input_tokens": 200, "output_tokens": 100, "output_tokens_details": {"reasoning_tokens": 50}}, **overrides}


def run(model_file, **kwargs):
    return annotate_model(str(model_file), annotate="reactions", reaction_method="rrf_grounded",
        llm_model="gpt-6.1-terra", reaction_retriever=TinyRetriever(), **kwargs)


@pytest.mark.parametrize("mode", ["reactions", "both"])
@pytest.mark.parametrize("override", [False, True])
def test_grounded_biomass_filter(model_file, tmp_path, monkeypatch, mode, override):
    """REG-002: biomass metadata excludes only its containing reaction."""
    from core.reaction import query_enrichment

    doc = load_model(model_file)
    model = doc.getModel()
    for sid, name in (("preBiOmAsS_post", "plain"), ("named", "preBIOMASSpost"),
                      ("H", "Proton"), ("Degrade", "Degrade")):
        species = model.createSpecies()
        species.setId(sid)
        species.setName(name)
        species.setCompartment("cell")
        species.setConstant(False)
        species.setHasOnlySubstanceUnits(False)
        species.setBoundaryCondition(False)
    cases = {
        "preBIOMASSpost": ("plain", "a", "b"),
        "by_name": ("prebIoMaSsPost", "a", "b"),
        "reactant_id": ("", "preBiOmAsS_post", "b"),
        "product_id": ("", "a", "preBiOmAsS_post"),
        "reactant_name": ("", "named", "b"),
        "product_name": ("", "a", "named"),
        "atp_drain": ("", "a", "Degrade"),
        "proton_drain": ("", "H", "Degrade"),
    }
    for rid, (name, lhs, rhs) in cases.items():
        reaction = model.createReaction()
        reaction.setId(rid)
        reaction.setName(name)
        reaction.setReversible(False)
        reaction.setFast(False)
        for ref, sid in ((reaction.createReactant(), lhs), (reaction.createProduct(), rhs)):
            ref.setSpecies(sid)
            ref.setStoichiometry(1)
            ref.setConstant(True)
    model.getReaction("first").createModifier().setSpecies("preBiOmAsS_post")
    path = tmp_path / "biomass.xml"
    assert libsbml.writeSBMLToFile(doc, str(path))
    original = path.read_bytes()
    baseline = {q["reaction_id"]: q for q in build_queries(path)}
    extracted, retrieved, selected = [], [], []
    actual_extract = query_enrichment.extract_context
    evidence = TinyRetriever().retrieve("ATP")

    def extract(model, reaction, *args):
        extracted.append(reaction.getId())
        return actual_extract(model, reaction, *args)

    class Retriever:
        def retrieve(self, query, **kwargs):
            retrieved.append(query)
            return evidence

    def transport(body):
        assert body["instructions"].endswith(grounded.ARTIFICIAL_SINK_INSTRUCTION)
        selected.append(body["input"])
        return response(valid_answer(abstain="Degrade" in body["input"]))

    monkeypatch.setattr(query_enrichment, "extract_context", extract)
    if mode == "both":
        species_stage_stub(monkeypatch, path, pd.DataFrame(columns=["id", "annotation"]))
    result = annotate_model(str(path), annotate=mode, llm_model="gpt-6.1-terra", reaction_retriever=Retriever(),
                            reaction_transport=transport, include_exchange_reactions=override,
                            save_to=str(tmp_path / "predictions"))
    excluded = dict.fromkeys(list(cases)[:6], "biomass")
    excluded.update(boundary="empty_reactants", formerly_omitted="empty_products")
    if override:
        excluded.clear()
    eligible = sorted(set(baseline) - excluded.keys())
    assert set(extracted) == set(eligible) and len(extracted) == len(eligible)
    assert retrieved == [baseline[rid]["query_enrichment"]["bm25_query"] for rid in eligible]
    assert selected == [grounded.render_input(baseline[rid]["query"], evidence) for rid in eligible]
    rows = result.reaction_recommendations_df.set_index("id")
    artifacts = {row["reaction_id"]: row for row in result.reaction_evidence}
    assert set(rows.index) == set(artifacts) == set(baseline)
    assert rows.loc[["atp_drain", "proton_drain"], "status"].tolist() == ["abstained", "abstained"]
    assert rows.at["first", "status"] == "selected"
    for rid, reason in excluded.items():
        assert rows.at[rid, "status"] == "exchange_skipped"
        assert rows.at[rid, "exclusion_reason"] == artifacts[rid]["exclusion_reason"] == reason
        assert rows.at[rid, "annotation"] == "" and pd.isna(rows.at[rid, "biological_abstain"])
        assert not {"query", "evidence", "provider_payload", "response"} & artifacts[rid].keys()
    assert path.read_bytes() == original


@pytest.mark.parametrize("include_exchange", [None, True], ids=["default", "opt_in"])
def test_grounded_exchange_filter(tmp_path, monkeypatch, include_exchange):
    """REG-001: skip structurally one-sided reactions before retrieval."""
    doc = libsbml.SBMLDocument(3, 1)
    model = doc.createModel()
    model.setId("exchange_filter")
    for cid in ("c", "e"):
        compartment = model.createCompartment()
        compartment.setId(cid)
        compartment.setConstant(True)
    for sid, cid in (("A_c", "c"), ("B", "c"), ("C", "c"), ("A_e", "e"), ("enzyme", "c")):
        species = model.createSpecies()
        species.setId(sid)
        species.setName("eEC2.7.9.2" if sid == "enzyme" else sid)
        species.setCompartment(cid)
        species.setConstant(False)
        species.setHasOnlySubstanceUnits(False)
        species.setBoundaryCondition(sid == "A_e")  # Not an eligibility criterion.
    cases = {
        "exchange": ([], ["A_c"], True),
        "sink": (["A_c"], [], True),
        "demand": (["A_c"], [], False),
        "enzyme_degradation": (["enzyme"], [], False),
        "transformation": (["A_c", "B"], ["C"], False),
        "transport": (["A_c"], ["A_e"], False),
    }
    for rid, (lhs, rhs, reversible) in cases.items():
        reaction = model.createReaction()
        reaction.setId(rid)
        reaction.setMetaId("meta_" + rid)
        reaction.setReversible(reversible)
        reaction.setFast(False)
        for side, create in ((lhs, reaction.createReactant), (rhs, reaction.createProduct)):
            for sid in side:
                ref = create()
                ref.setSpecies(sid)
                ref.setStoichiometry(1)
                ref.setConstant(True)
    path = tmp_path / "exchange_filter.xml"
    assert libsbml.writeSBMLToFile(doc, str(path))

    queries = build_queries(path)
    eligible = set(cases) if include_exchange else {"transformation", "transport"}
    expected = [q for q in queries if q["reaction_id"] in eligible]
    calls = {key: [] for key in ("retrieve", "encode", "bm25", "dense", "rrf", "select")}
    worker = object.__new__(retrieval.ReactionRetriever)
    worker.catalog = TinyRetriever.catalog
    worker.ids = sorted(worker.catalog)
    worker.bm25 = retrieval.BM25([{"kegg_id": kid, "text": retrieval.document_text(kid, worker.catalog[kid])}
                                  for kid in worker.ids])
    worker.embeddings = np.ones((len(worker.ids), 1), dtype=np.float32)

    def spy(key, fn):
        def capture(*args, **kwargs):
            calls[key].append(args[0])
            return fn(*args, **kwargs)
        return capture

    monkeypatch.setattr(worker, "retrieve", spy("retrieve", worker.retrieve))
    monkeypatch.setattr(worker, "encode", spy("encode", lambda texts: np.ones((len(texts), 1), dtype=np.float32)))
    monkeypatch.setattr(worker.bm25, "rank", spy("bm25", worker.bm25.rank))
    monkeypatch.setattr(worker, "dense_ranking", spy("dense", worker.dense_ranking))
    monkeypatch.setattr(retrieval, "fusion", spy("rrf", retrieval.fusion))
    selected = valid_answer() | {"predicted_kegg_id": "R00001"}
    calls["rrf"].clear()  # The response fixture invokes its own tiny retriever.
    kwargs = {} if include_exchange is None else {"include_exchange_reactions": include_exchange}
    result = annotate_model(str(path), annotate="reactions", reaction_method="rrf_grounded",
                            llm_model="gpt-6.1-terra", reaction_retriever=worker,
                            reaction_transport=spy("select", lambda body: response(selected)), **kwargs)

    assert calls["retrieve"] == calls["bm25"] == [q["query_enrichment"]["bm25_query"] for q in expected]
    assert calls["encode"] == [[q["query_enrichment"]["dense_query"]] for q in expected]
    assert len(calls["dense"]) == len(calls["rrf"]) == len(calls["select"]) == len(eligible)
    assert result.metrics["provider_attempts"] == len(eligible)
    rows = result.reaction_recommendations_df.set_index("id")
    artifacts = {a["reaction_id"]: a for a in result.reaction_evidence}
    assert set(rows.index) == set(artifacts) == set(cases)
    assert set(rows.loc[sorted(eligible), "status"]) == {"selected"}
    assert set(rows.loc[sorted(eligible), "annotation"]) == {"KEGG:R00001"}
    for rid in set(cases) - eligible:
        assert rows.at[rid, "status"] == "exchange_skipped"
        assert rows.at[rid, "annotation"] == ""
        assert pd.isna(rows.at[rid, "biological_abstain"])
        assert not {"retrieval_query_sha256", "evidence", "provider_payload", "response"} & artifacts[rid].keys()
    # Export an annotated copy using the public API's recommendation controls.
    output = tmp_path / "filtered.xml"
    reviewed = result.reaction_recommendations_df.copy()
    reviewed.loc[reviewed["status"] == "selected", "update_annotation"] = "add"
    write_reaction_annotations(str(path), reviewed, str(output))
    annotated_doc = libsbml.readSBMLFromFile(str(output))
    annotated = annotated_doc.getModel()
    assert {r.getId() for r in annotated.getListOfReactions()} == set(cases)
    for rid in cases:
        assert bool(annotated.getReaction(rid).getNumCVTerms()) == (rid in eligible)


def test_arbitrary_model_all_reactions_names_no_identifiers(model_file):
    queries = build_queries(model_file)
    assert [q["reaction_id"] for q in queries] == ["boundary", "first", "formerly_omitted"]
    assert "2 a => b" in queries[1]["query"]
    assert "unknown mixture" in queries[2]["query"]
    assert all("R12345" not in q["query"] for q in queries)
    assert all(len(TinyRetriever().retrieve(q["query"])) == 10 for q in queries)


@pytest.mark.parametrize("value,expected", [("CHEBI:123", "CHEBI:123"), ("https://identifiers.org/chebi/CHEBI:123", "CHEBI:123"),
    ("KEGG:C00001", "C00001"), ("https://identifiers.org/kegg.compound/C00001", "C00001"),
    ("KEGG:R00001", None), ("UNIPROT:P12345", None)])
def test_compound_identifier_formats(value, expected):
    assert compound_id(value) == expected


@pytest.mark.parametrize("status,qualifier,component,expected", [
    ("supported", "is", "", True), ("unresolved", "is", "", False),
    ("not_applicable", "is", "", False), ("", "is", "", False), ("unexpected", "is", "", False),
    ("supported", "hasPart", "", False), ("supported", "is", "component", False),
    ("supported", "isVersionOf", "", False)])
def test_species_status_qualifier_contract(model_file, status, qualifier, component, expected):
    frame = pd.DataFrame([{"id": "a", "annotation": "CHEBI:123", "identity_status": status,
                           "qualifier": qualifier, "component_id": component}])
    queries = build_queries(model_file, frame)
    assert ("ChEBI=CHEBI:123" in queries[1]["original_query"]) == expected
    assert "CHEBI:123" not in queries[1]["query"]
    assert "ATP" in queries[1]["query"]
    assert queries[1]["species_evidence"]["a"]["records"][0]["identity_status"] != "supported" or status == "supported"


def test_ties_alternatives_conflicts_legacy_and_direct_compound(model_file):
    frame = pd.DataFrame([{"id": "a", "annotation": x} for x in ["CHEBI:123", "CHEBI:123", "CHEBI:456", "KEGG:C00001"]])
    query = build_queries(model_file, frame)[1]
    assert query["original_query"].count("CHEBI:123") == 1
    assert "ChEBI=CHEBI:123,CHEBI:456" in query["original_query"]
    assert "KEGG-compound=C00001" in query["query"]
    assert "CHEBI:" not in query["query"]
    assert query["species_evidence"]["a"]["records"][0]["identity_status"] == "legacy_unassessed"
    frame["identity_status"] = ["supported", "unresolved", "supported", "supported"]
    query = build_queries(model_file, frame)[1]
    assert "CHEBI:123" not in query["original_query"]
    assert query["species_evidence"]["a"]["conflicting_identifiers"] == ["CHEBI:123"]


@pytest.mark.parametrize("qualifier,component", [("hasPart", ""), ("isVersionOf", ""),
    ("isDescribedBy", ""), ("is", "component")])
@pytest.mark.parametrize("legacy", [False, True])
def test_identity_survives_same_identifier_relationship_rows(model_file, qualifier, component, legacy):
    rows = [{"id": "a", "annotation": "CHEBI:15422", "qualifier": "is", "component_id": ""},
            {"id": "a", "annotation": "CHEBI:15422", "qualifier": qualifier, "component_id": component}]
    if not legacy:
        for row in rows:
            row["identity_status"] = "supported"
    queries = []
    for ordered in [rows, rows[::-1]]:
        query = build_queries(model_file, pd.DataFrame(ordered))[1]
        queries.append(query["query"])
        ev = query["species_evidence"]["a"]
        assert ev["chebi"] == ["CHEBI:15422"]
        assert ev["conflicting_identifiers"] == []
        identity = next(r for r in ev["records"] if r["qualifier"] == "is" and not r["component_id"])
        relation = next(r for r in ev["records"] if r is not identity)
        assert identity["eligible"] and identity["included"] and identity["usable"]
        assert identity["assertion_scope"] == "whole_species_identity"
        assert not relation["eligible"] and not relation["included"] and not relation["identity_veto"]
        assert relation["raw_annotation"] == "CHEBI:15422" and relation["exclusion_reason"]
        assert relation["identity_status"] == ("legacy_unassessed" if legacy else "supported")
    assert queries[0] == queries[1]


@pytest.mark.parametrize("status", ["unresolved", "", None, "not_applicable", "unknown"])
def test_actual_identity_conflicts_veto_independent_of_order(model_file, status):
    rows = [{"id": "a", "annotation": "CHEBI:15422", "qualifier": "is", "identity_status": "supported"},
            {"id": "a", "annotation": "CHEBI:15422", "qualifier": "", "identity_status": status}]
    for ordered in [rows, rows[::-1]]:
        ev = build_queries(model_file, pd.DataFrame(ordered))[1]["species_evidence"]["a"]
        assert ev["chebi"] == [] and ev["conflicting_identifiers"] == ["CHEBI:15422"]
        allowed = next(r for r in ev["records"] if r["identity_status"] == "supported")
        rejected = next(r for r in ev["records"] if r is not allowed)
        assert allowed["eligible"] and not allowed["included"] and not allowed["usable"]
        assert allowed["exclusion_reason"] == "identity_conflict"
        assert rejected["identity_veto"] and not rejected["eligible"]


def test_qualifier_abstention_on_whole_identity_still_vetoes(model_file):
    rows = [{"id": "a", "annotation": "CHEBI:15422", "identity_status": "supported", "qualifier": "is"},
            {"id": "a", "annotation": "CHEBI:15422", "identity_status": "supported", "qualifier": "is", "qualifier_status": "abstain"}]
    for ordered in [rows, rows[::-1]]:
        ev = build_queries(model_file, pd.DataFrame(ordered))[1]["species_evidence"]["a"]
        assert ev["chebi"] == [] and ev["conflicting_identifiers"] == ["CHEBI:15422"]
        assert any(r["identity_veto"] and r["exclusion_reason"] == "qualifier_abstention" for r in ev["records"])


@pytest.mark.parametrize("status", ["supported", "unresolved", "", "unknown"])
def test_component_and_relationship_only_rows_never_become_identity_or_veto(model_file, status):
    rows = [{"id": "a", "annotation": "CHEBI:15422", "identity_status": status, "qualifier": "hasPart"},
            {"id": "a", "annotation": "CHEBI:15422", "identity_status": status, "qualifier": "is", "component_id": "part"}]
    for ordered in [rows, rows[::-1]]:
        ev = build_queries(model_file, pd.DataFrame(ordered))[1]["species_evidence"]["a"]
        assert ev["chebi"] == [] and ev["conflicting_identifiers"] == []
        assert len(ev["records"]) == 2
        assert all(not r["eligible"] and not r["included"] and not r["identity_veto"] for r in ev["records"])
        # Even unresolved component statements cannot veto a separate whole identity.
        whole = {"id": "a", "annotation": "CHEBI:15422", "identity_status": "supported", "qualifier": "is"}
        assert build_queries(model_file, pd.DataFrame(ordered + [whole]))[1]["species_evidence"]["a"]["chebi"] == ["CHEBI:15422"]


def test_legacy_column_absence_differs_from_modern_missing_status(model_file):
    frame = pd.DataFrame([{"id": "a", "annotation": "CHEBI:15422", "qualifier": "is"}])
    legacy = build_queries(model_file, frame)[1]["species_evidence"]["a"]
    frame["identity_status"] = None
    modern = build_queries(model_file, frame)[1]["species_evidence"]["a"]
    assert legacy["chebi"] == ["CHEBI:15422"] and modern["chebi"] == []
    assert legacy["records"][0]["identity_status"] == "legacy_unassessed"
    assert modern["records"][0]["identity_status"] == "missing"
    assert modern["records"][0]["identity_veto"]


@pytest.mark.parametrize("qualifier", [libsbml.BQB_HAS_PART, libsbml.BQB_IS_VERSION_OF, libsbml.BQB_IS_DESCRIBED_BY])
@pytest.mark.parametrize("with_identity", [False, True])
def test_same_sbml_uri_under_multiple_qualifiers(model_file, qualifier, with_identity):
    doc = load_model(model_file)
    queries = []
    qualifiers = [libsbml.BQB_IS, qualifier] if with_identity else [qualifier]
    for order in [qualifiers, qualifiers[::-1]]:
        species = doc.getModel().getSpecies("a")
        # addCVTerm deduplicates the URI across qualifiers. Construct the RDF
        # directly, as upstream's updated annotation writer does, then reparse.
        blocks = "".join(
            f'<bqbiol:{name}><rdf:Bag><rdf:li rdf:resource="https://identifiers.org/chebi/CHEBI:15422"/>'
            f'</rdf:Bag></bqbiol:{name}>'
            for name in [libsbml.BiolQualifierType_toString(kind) for kind in order])
        assert species.setAnnotation(
            '<annotation><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" '
            'xmlns:bqbiol="http://biomodels.net/biology-qualifiers/">'
            f'<rdf:Description rdf:about="#meta_a">{blocks}</rdf:Description>'
            '</rdf:RDF></annotation>') == 0
        assert libsbml.writeSBMLToFile(doc, str(model_file))
        query = build_queries(model_file)[1]
        queries.append(query["query"])
        ev = query["species_evidence"]["a"]
        assert ev["chebi"] == (["CHEBI:15422"] if with_identity else [])
        assert ev["conflicting_identifiers"] == []
        assert len(ev["records"]) == len(qualifiers)
        assert all(r["included"] == (r["qualifier"] == "is") for r in ev["records"])
        # An authoritative table still suppresses the old SBML identity.
        modern = pd.DataFrame([{"id": "a", "annotation": "CHEBI:15422", "identity_status": "unresolved"}])
        handoff = build_queries(model_file, modern)[1]["species_evidence"]["a"]
        assert handoff["chebi"] == [] and {r["source"] for r in handoff["records"]} == {"recommendation"}
    assert queries[0] == queries[1]


def test_sbml_evidence_qualifiers_and_unresolved_override(model_file):
    doc = load_model(model_file)
    species = doc.getModel().getSpecies("a")
    for qualifier, uri in [(libsbml.BQB_IS, "https://identifiers.org/kegg.compound/C00001"),
                           (libsbml.BQB_HAS_PART, "https://identifiers.org/chebi/CHEBI:123")]:
        term = libsbml.CVTerm(libsbml.BIOLOGICAL_QUALIFIER)
        term.setBiologicalQualifierType(qualifier)
        term.addResource(uri)
        species.addCVTerm(term)
    libsbml.writeSBMLToFile(doc, str(model_file))
    ev = build_queries(model_file)[1]["species_evidence"]["a"]
    assert ev["kegg_compound"] == ["C00001"] and ev["chebi"] == []
    frame = pd.DataFrame([{"id": "a", "annotation": "KEGG:C00001", "identity_status": "unresolved"}])
    assert build_queries(model_file, frame)[1]["species_evidence"]["a"]["kegg_compound"] == []


def test_csv_dataframe_equivalence(model_file, tmp_path):
    frame = pd.DataFrame([{"id": "a", "annotation": "CHEBI:123"}])
    path = tmp_path / "species.csv"
    frame.to_csv(path, index=False)
    assert build_queries(model_file, frame) == build_queries(model_file, path)
    result = run(model_file, species_recommendations_df=path, dry_run=True)
    pd.testing.assert_frame_equal(result.species_recommendations_df, frame)


@pytest.mark.parametrize("kind,expected", [("valid", "selected"), ("abstain", "abstained"),
    ("incomplete", "incomplete"), ("incomplete_message", "incomplete"), ("schema", "schema_invalid"), ("outside", "evidence_noncompliant"),
    ("wrong_rank", "evidence_noncompliant"), ("empty", "empty_response"), ("failed", "provider_error"),
    ("refusal", "refusal"), ("wrong_model", "provider_error"), ("exception", "provider_error")])
def test_response_outcomes_coverage_usage(model_file, kind, expected):
    attempts = []
    def transport(body):
        attempts.append(body)
        if kind == "exception":
            raise RuntimeError("synthetic provider failure")
        answer = valid_answer(kind == "abstain")
        if kind == "schema":
            answer["abstain"] = "false"
        if kind == "outside":
            answer["predicted_kegg_id"] = "R99999"
        if kind == "wrong_rank":
            answer["selected_evidence_rank"] = 10
        raw = response(answer)
        if kind in {"incomplete", "failed"}:
            raw["status"] = kind
        if kind == "incomplete_message":
            raw["output"][0]["status"] = "incomplete"
        if kind == "empty":
            raw["output"] = []
        if kind == "refusal":
            raw["output"][0]["content"] = [{"type": "refusal", "refusal": "no"}]
        if kind == "wrong_model":
            raw["model"] = "different-model"
        return raw
    result = run(model_file, reaction_transport=transport, max_completion_tokens=2048, reaction_reasoning_effort="medium")
    assert isinstance(result, AnnotationResult)
    assert len(result.recommendations_df) == 3 and len(attempts) == 1
    assert result.metrics["coverage"]["status_counts"] == {"exchange_skipped": 2, expected: 1}
    assert all(body["max_output_tokens"] == 2048 and body["reasoning"] == {"effort": "medium"} for body in attempts)
    if kind not in {"valid", "abstain"}:
        assert result.recommendations_df.biological_abstain.isna().all()
        assert result.recommendations_df.annotation.eq("").all()
    if kind != "exception":
        assert result.metrics["llm_usage"]["output_tokens"] == 100
        assert result.metrics["llm_usage"]["records"][0]["output_tokens_details"]["reasoning_tokens"] == 50
    assert json.loads(Path(str(model_file) + "_reaction_metrics.json").read_text())["coverage"]["total_reactions"] == 3
    assert len(Path(str(model_file) + "_reaction_evidence.jsonl").read_text().splitlines()) == 3


def test_dry_run_combined_no_provider_or_species_calls(model_file, monkeypatch):
    def forbidden(*a, **k):
        pytest.fail("species or provider inference attempted")
    monkeypatch.setattr(workflow, "get_species_recommendations_direct", forbidden)
    result = annotate_model(str(model_file), annotate="both", reaction_method="rrf_grounded", dry_run=True,
        llm_model="gpt-6.1-terra", reaction_retriever=TinyRetriever(), reaction_transport=forbidden)
    assert result.metrics["provider_attempts"] == 0
    assert result.metrics["species_stage"]["status"] == "skipped_dry_run"
    assert result.metrics["coverage"]["status_counts"] == {"exchange_skipped": 2, "planned": 1}


def test_combined_passes_complete_species_table_not_chebi_filter(model_file, monkeypatch):
    real = workflow.annotate_single_model
    frame = pd.DataFrame([{"id": "a", "annotation": "KEGG:C00001", "identity_status": "supported"}])
    def species_stage(*args, **kwargs):
        assert kwargs["annotate"] == "species" and kwargs["predict_qualifiers"]
        result = AnnotationResult(frame, {"test": True}, model_file=str(model_file), conversation_history=[],
            entities_to_evaluate=["a"], entity_type="chemical", database="chebi", method="direct", llm_model="gpt-6.1-terra", top_k=3)
        result.species_recommendations_df = frame
        return result
    monkeypatch.setattr(workflow, "annotate_single_model", species_stage)
    result = real(str(model_file), annotate="both", reaction_method="rrf_grounded", predict_qualifiers=True,
        llm_model="gpt-6.1-terra", reaction_retriever=TinyRetriever(), reaction_transport=lambda body: response())
    assert result.species_recommendations_df is frame
    assert "KEGG-compound=C00001" in result.reaction_evidence[1]["query"]
    saved_metrics = json.loads(Path(str(model_file) + "_reaction_metrics.json").read_text())
    assert saved_metrics["species_stage"] == {"test": True}


def test_combined_missing_resources_prevents_species_spending(model_file, monkeypatch):
    def forbidden(*a, **k):
        pytest.fail("species stage must not run when reaction resources are missing")
    monkeypatch.setattr(workflow, "get_species_recommendations_direct", forbidden)
    result = annotate_model(str(model_file), annotate="both", reaction_method="rrf_grounded")
    assert result.metrics["coverage"]["status_counts"] == {"exchange_skipped": 2, "resource_error": 1}
    assert result.metrics["species_stage"]["status"] == "skipped_resource_error"
    assert result.metrics["provider_attempts"] == 0


def test_resource_and_input_failure_accounting(model_file):
    result = annotate_model(str(model_file), annotate="reactions", reaction_method="rrf_grounded", dry_run=True)
    assert result.metrics["coverage"]["status_counts"] == {"exchange_skipped": 2, "resource_error": 1}
    result = run(model_file, species_recommendations_df=pd.DataFrame([{"id": "absent", "annotation": "CHEBI:1"}]))
    assert result.metrics["coverage"]["status_counts"] == {"exchange_skipped": 2, "input_error": 1}
    assert result.metrics["provider_attempts"] == 0


def test_explicit_rulebased_option_keeps_existing_dispatch(model_file, monkeypatch):
    calls = []
    def old_loader(model, species):
        calls.append(model)
        return pd.DataFrame()
    monkeypatch.setattr(workflow, "_load_species_recommendations", old_loader)
    monkeypatch.setattr(grounded, "annotate_grounded", lambda *a, **k: pytest.fail("grounded path entered for baseline"))
    with pytest.warns(DeprecationWarning, match="reaction_method='rulebased'"):
        frame, metrics = annotate_model(str(model_file), annotate="reactions", reaction_method="rulebased")
    assert frame.empty and "No species ChEBI annotations" in metrics["error"]
    assert len(calls) == 1


def test_payload_identity_includes_every_provider_input_excludes_sidecar():
    evidence = TinyRetriever().retrieve("ATP")
    body = grounded.provider_payload("ATP", evidence)
    assert "provenance" not in body["input"]
    changed = [{**e, "provenance": {"path": "different", "sha256": "actual"}} for e in evidence]
    assert body == grounded.provider_payload("ATP", changed)
    for options in [{"max_output_tokens": 512}, {"model": "gpt-5.6"}, {"reasoning_effort": "high"}]:
        assert grounded.digest(body) != grounded.digest(grounded.provider_payload("ATP", evidence, **options))
    changed[0]["fused_score"] += 1e-12
    assert grounded.digest(body) != grounded.digest(grounded.provider_payload("ATP", changed))


def test_deterministic_fusion_matches_selected_implementation():
    from benchmark.scripts import phase3_retrieval, phase3b_release
    docs = [{"kegg_id": k, "text": retrieval.document_text(k, fields)} for k, fields in TinyRetriever.catalog.items()]
    for q in ["ATP", "2 ATP + water => ADP", "unseen", ""]:
        assert retrieval.BM25(docs).rank(q) == phase3_retrieval.BM25(docs).rank(q)
        assert retrieval.tokenise(q) == phase3_retrieval.tokenise(q)
    components = [list(TinyRetriever.catalog)[:5], list(TinyRetriever.catalog)[::-1][:7]]
    assert retrieval.fusion(components, list(TinyRetriever.catalog)) == phase3b_release.reciprocal_rank_fusion_complete(components, list(TinyRetriever.catalog))
    with pytest.raises(ValueError):
        retrieval.fusion([["R99999"]], list(TinyRetriever.catalog))


def test_missing_and_tampered_resources_never_download(tmp_path):
    with pytest.raises((ValueError, FileNotFoundError)):
        retrieval.verify_model_dir(tmp_path)
    invalid = tmp_path / "bad.zip"
    invalid.write_bytes(b"not a selected checkpoint")
    with pytest.raises(ValueError):
        retrieval.install_resources(invalid, tmp_path / "install")
    assert not (tmp_path / "install").exists()


def test_gpu_unavailable_is_explicit_error(monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="CUDA requested but unavailable"):
        retrieval.ReactionRetriever(retrieval.RetrievalResources("missing", "missing", device="cuda"))


def test_retriever_instance_cache(monkeypatch):
    retrieval.load_retriever.cache_clear()
    calls = []
    monkeypatch.setattr(retrieval, "ReactionRetriever", lambda resource: calls.append(resource) or object())
    resource = retrieval.RetrievalResources("catalog", "encoder")
    assert retrieval.load_retriever(resource) is retrieval.load_retriever(resource)
    assert len(calls) == 1
    retrieval.load_retriever.cache_clear()


def test_writer_preserves_species_and_reaction_qualifiers(model_file, tmp_path):
    before = model_file.read_bytes()
    result = run(model_file, reaction_transport=lambda body: response())
    assert model_file.read_bytes() == before
    doc = load_model(model_file)
    reaction = doc.getModel().getReaction("first")
    reaction.setMetaId("original_meta")
    term = libsbml.CVTerm(libsbml.BIOLOGICAL_QUALIFIER)
    term.setBiologicalQualifierType(libsbml.BQB_IS_DESCRIBED_BY)
    term.addResource("https://identifiers.org/pubmed/123")
    reaction.addCVTerm(term)
    term = libsbml.CVTerm(libsbml.BIOLOGICAL_QUALIFIER)
    term.setBiologicalQualifierType(libsbml.BQB_HAS_PART)
    term.addResource("https://identifiers.org/chebi/CHEBI:123")
    doc.getModel().getSpecies("a").addCVTerm(term)
    species_xml = doc.getModel().getSpecies("a").toSBML()
    libsbml.writeSBMLToFile(doc, str(model_file))
    rows = result.recommendations_df.copy()
    rows.loc[rows.id.eq("first"), "update_annotation"] = "add"
    output = tmp_path / "reviewed.xml"
    write_reaction_annotations(model_file, rows, output)
    parsed = load_model(output).getModel().clone()
    rxn = parsed.getReaction("first")
    terms = {term.getBiologicalQualifierType(): [term.getResourceURI(i) for i in range(term.getNumResources())] for term in rxn.getCVTerms()}
    assert libsbml.BQB_IS_DESCRIBED_BY in terms and libsbml.BQB_IS in terms
    assert parsed.getSpecies("a").toSBML() == species_xml
    assert not parsed.getSpecies("b").getNumCVTerms()
    assert not parsed.getReaction("boundary").getNumCVTerms()
    assert rxn.getMetaId() == "original_meta"
    with pytest.raises(ValueError):
        write_reaction_annotations(model_file, rows, model_file)
    with pytest.raises(ValueError):
        bad = rows.copy()
        bad.loc[bad.id.eq("first"), "id"] = "a"
        write_reaction_annotations(model_file, bad, tmp_path / "bad.xml")
    with pytest.raises(ValueError, match="new evidence-validated run"):
        result.revise("change reaction")


def test_runtime_has_no_benchmark_imports():
    import ast
    for path in Path(retrieval.__file__).parent.glob("*.py"):
        if path.name not in {"retrieval.py", "grounded.py", "species_evidence.py", "query_enrichment.py", "compact_query.py", "writer.py"}:
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("benchmark")
            if isinstance(node, ast.Import):
                assert all(not alias.name.startswith("benchmark") for alias in node.names)


@pytest.mark.parametrize("existing_qualifier", ["isVersionOf", "hasPart"])
def test_reaction_writer_retains_same_uri_under_distinct_qualifiers(model_file, tmp_path, existing_qualifier):
    uri = "https://identifiers.org/kegg.reaction/R00001"
    document = load_model(model_file)
    reaction = document.getModel().getReaction("first")
    reaction.setMetaId("original_meta")
    assert reaction.setAnnotation(
        '<annotation><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" '
        'xmlns:bqbiol="http://biomodels.net/biology-qualifiers/" '
        'xmlns:bqmodel="http://biomodels.net/model-qualifiers/">'
        '<rdf:Description rdf:about="#original_meta">'
        f'<bqbiol:{existing_qualifier}><rdf:Bag><rdf:li rdf:resource="{uri}"/>'
        f'</rdf:Bag></bqbiol:{existing_qualifier}>'
        '<bqmodel:isDescribedBy><rdf:Bag><rdf:li rdf:resource="urn:kept:model"/>'
        '</rdf:Bag></bqmodel:isDescribedBy></rdf:Description></rdf:RDF></annotation>') == 0
    assert libsbml.writeSBMLToFile(document, str(model_file))
    original = model_file.read_bytes()
    rows = pd.DataFrame([{"id": "first", "annotation": "KEGG:R00001", "status": "selected",
                          "qualifier": "is", "update_annotation": "add"}])
    output = tmp_path / "reviewed.xml"
    write_reaction_annotations(model_file, rows, output)
    doc = load_model(output)
    reaction = doc.getModel().getReaction("first")
    biology = {libsbml.BiolQualifierType_toString(term.getBiologicalQualifierType()):
               [term.getResourceURI(i) for i in range(term.getNumResources())]
               for term in reaction.getCVTerms() if term.getQualifierType() == libsbml.BIOLOGICAL_QUALIFIER}
    assert biology == {existing_qualifier: [uri], "is": [uri]}
    assert "urn:kept:model" in reaction.getAnnotationString()
    assert reaction.getMetaId() == "original_meta" and model_file.read_bytes() == original
    repeated = tmp_path / "reviewed_again.xml"
    write_reaction_annotations(output, rows, repeated)
    second = load_model(repeated)
    assert second.getModel().getReaction("first").getAnnotationString() == reaction.getAnnotationString()


@pytest.mark.slow
def test_frozen_validation_components_fusion_parity():
    """Only frozen validation queries/rankings; no split, labels or test data."""
    import lzma
    from benchmark.scripts import phase3b_release as release
    bm = {(r["model_id"], r["reaction_id"]): r["ranked_ids"] for r in
          map(json.loads, release.BM25_RANKINGS.read_text().splitlines())}
    dense = {(r["model_id"], r["reaction_id"]): r["ranked_ids"] for r in
             map(json.loads, release.SELECTED_RANKINGS.read_text().splitlines())}
    with lzma.open(release.FUSION_OUT / release.FUSION_RANKING_NAME, "rt") as handle:
        frozen = [json.loads(line) for line in handle if line.strip()]
    assert len(frozen) == 969
    for row in frozen:
        key = row["model_id"], row["reaction_id"]
        assert row["split"] == "validation"
        assert retrieval.fusion([bm[key], dense[key]], row["ranked_ids"]) == row["ranked_ids"]


def test_reaction_writer_does_not_confuse_identifier_namespaces(model_file, tmp_path):
    document = load_model(model_file)
    reaction = document.getModel().getReaction("first")
    reaction.setMetaId("original_meta")
    term = libsbml.CVTerm(libsbml.BIOLOGICAL_QUALIFIER)
    term.setBiologicalQualifierType(libsbml.BQB_IS)
    term.addResource("https://example.invalid/other/R00001")
    assert reaction.addCVTerm(term) == 0
    assert libsbml.writeSBMLToFile(document, str(model_file))
    rows = pd.DataFrame([{"id": "first", "annotation": "KEGG:R00001", "status": "selected",
                          "qualifier": "is", "update_annotation": "add"}])
    output = tmp_path / "reviewed.xml"
    write_reaction_annotations(model_file, rows, output)
    doc = load_model(output)
    resources = {term.getResourceURI(i) for term in doc.getModel().getReaction("first").getCVTerms()
                 for i in range(term.getNumResources())}
    assert resources == {"https://example.invalid/other/R00001", "https://identifiers.org/kegg.reaction/R00001"}


@pytest.fixture
def enriched_model(model_file, monkeypatch):
    from core.reaction import query_enrichment

    monkeypatch.setattr(query_enrichment, "load_chemical_resources", lambda: (
        {"123": "adenosine triphosphate", "456": "ambiguous name"},
        {"CHEBI:123": ["C00002"], "CHEBI:456": ["C00001", "C00003"]}, {"fixture": True}))
    document = load_model(model_file)
    model = document.getModel()

    def annotate(entity, uri, qualifier=libsbml.BQB_IS):
        if not entity.isSetMetaId():
            entity.setMetaId("meta_" + entity.getId())
        term = libsbml.CVTerm(libsbml.BIOLOGICAL_QUALIFIER)
        term.setBiologicalQualifierType(qualifier)
        term.addResource(uri)
        assert entity.addCVTerm(term) == 0

    annotate(model.getSpecies("a"), "https://identifiers.org/chebi/CHEBI:123")
    annotate(model.getSpecies("b"), "https://identifiers.org/kegg.compound/C00008")
    r = model.getReaction("first")
    r.setName("EC 7.99.99.99 and EC:2.7.-.- and EC 1.2.x.4")
    annotate(r, "https://identifiers.org/ec-code/2.7.1.1", libsbml.BQB_IS_VERSION_OF)
    annotate(r, "https://identifiers.org/kegg.reaction/R00011")
    annotate(model, "https://identifiers.org/ec-code/1.9.9.9")
    for sid, enzyme in (("enzyme", True), ("unrelated", False), ("EC3p1p1p1_etc", False)):
        s = model.createSpecies()
        s.setId(sid)
        s.setName("Protein" if enzyme else "Uncharacterized modifier")
        s.setCompartment("cell")
        s.setBoundaryCondition(False)
        s.setHasOnlySubstanceUnits(False)
        s.setConstant(False)
        if enzyme:
            annotate(s, "urn:miriam:ec-code:1.2.3.4")
        assert r.createModifier().setSpecies(sid) == 0
    assert libsbml.writeSBMLToFile(document, str(model_file))
    return model_file


class EnrichmentRetriever(TinyRetriever):
    def __init__(self):
        self.calls = []

    def retrieve(self, query, *, dense_query=None):
        self.calls.append((query, dense_query))
        # Keep evidence fixed to exercise exact request reuse across changed query text.
        return super().retrieve("ATP")


def test_enrichment_public_reactions(enriched_model, tmp_path):
    retriever = EnrichmentRetriever()

    def transport(payload):
        assert "Reaction enzymes:" not in payload["input"]
        assert "Reaction-associated EC support (historical origin unverified)" in payload["input"]
        assert "supporting_evidence_ids to an empty list" in payload["instructions"]
        return response()

    result = annotate_model(str(enriched_model), annotate="reactions", reaction_retriever=retriever,
                            reaction_transport=transport, save_to=str(tmp_path / "enriched"),
                            include_exchange_reactions=True)  # Keep the one-sided query as the unenriched control.
    assert isinstance(result, AnnotationResult)
    artifacts = {a["reaction_id"]: a for a in result.reaction_evidence}
    first = artifacts["first"]
    assert set(artifacts) == {"first", "boundary", "formerly_omitted"}
    assert first["result"]["status"] == "selected"
    target = build_queries(enriched_model)[1]["query"]
    assert first["query"] == target
    assert first["request_sha256"] == grounded.digest(grounded.provider_payload(target, TinyRetriever().retrieve("ATP")))
    assert "KEGG-compound=C00008" in target
    assert "adenosine triphosphate" in target and "CHEBI:" not in target and "C00002" not in target
    assert '"association":"modifier"' in target and '"source":"SBML modifier annotation"' in target
    assert retriever.calls[2][1] is None  # no-enrichment fallback keeps the historical call
    fields = first["query_enrichment"]
    bm, dense = fields["bm25_query"], fields["dense_query"]
    assert bm.startswith(target.split("\nCanonical names", 1)[0])
    assert "C00002" in bm and "adenosine triphosphate" not in bm
    assert dense == "Equation: 2 a => b\nParticipants: ATP (adenosine triphosphate) [species=a]; ADP [species=b; KEGG-compound=C00008]"
    assert "CHEBI:" not in bm and "C00002" not in dense
    assert "R00011" not in bm + dense
    assert "1.9.9.9" not in bm + dense and "unrelated" not in bm + dense
    assert "2.7.-.-" not in bm + dense and "1.2.x.4" not in bm + dense
    assert {claim["syntax"] for claim in fields["ec_claims"]} == {"complete", "incomplete", "malformed"}
    assert all("EC=" + ec in bm for ec in ("7.99.99.99", "1.2.3.4", "3.1.1.1", "2.7.1.1"))
    assert "Reaction enzymes:" not in dense and "Canonical metabolites:" not in dense
    assert retriever.calls[1] == (bm, dense)
    assert first["retrieval_query_sha256"] != artifacts["formerly_omitted"]["retrieval_query_sha256"]
    assert len(first["evidence"]) == 10 and all(row["enzyme"] == "" for row in first["evidence"])
    assert fields["participants"][0]["compartment"] == "cell"
    assert fields["participants"][0]["stoichiometry"] == 2
    assert fields["ec_claims"][0]["qualifier"] == "isVersionOf"


def test_enrichment_public_combined_handoff_and_csv(enriched_model, monkeypatch, tmp_path):
    table = pd.DataFrame([
        {"id": "a", "annotation": "CHEBI:456", "identity_status": "supported", "qualifier": "is"},
        {"id": "b", "annotation": "CHEBI:123", "identity_status": "supported", "qualifier": "hasPart"},
        {"id": "b", "annotation": "CHEBI:123", "identity_status": "supported", "qualifier": "is"},
        {"id": "b", "annotation": "CHEBI:123", "identity_status": "unresolved", "qualifier": "is"},
    ])
    species_stage_stub(monkeypatch, enriched_model, table)
    opts = {"reaction_retriever": EnrichmentRetriever()}
    combined = annotate_model(str(enriched_model), annotate="both", reaction_transport=lambda _: response(),
                              save_to=str(tmp_path / "combined"), **opts)
    species_path = tmp_path / "reviewed_species.csv"
    table.to_csv(species_path, index=False)
    csv_result = annotate_model(str(enriched_model), annotate="reactions", dry_run=True,
                                species_recommendations_df=species_path, save_to=str(tmp_path / "csv"), **opts)
    dataframe = annotate_model(str(enriched_model), annotate="reactions", dry_run=True,
                               species_recommendations_df=table, save_to=str(tmp_path / "df"), **opts)
    assert combined.species_recommendations_df is table
    assert csv_result.recommendations_df.equals(dataframe.recommendations_df)
    assert list(combined.recommendations_df) == list(csv_result.recommendations_df) + ["match_score", "reasoning_summary"]
    a = combined.reaction_evidence[1]
    assert a["query_enrichment"]["dense_query"] == a["query"].split("\nReaction-associated EC", 1)[0]
    assert a["query_enrichment"]["bm25_query"].startswith(a["query_enrichment"]["dense_query"] + "\nReaction enzymes:")
    assert "Canonical names" not in a["query"] and "C00003" not in a["query"]
    assert a["query_enrichment"]["participants"][0]["mapped_alternatives"] == ("C00001", "C00003")
    assert a["query_enrichment"]["participants"][1]["conflict"]
    assert combined.metrics["configuration"]["dense_query_version"] == "phase3e-q2-no-chebi-v1"

    before = enriched_model.read_bytes()
    rows = combined.recommendations_df.copy()
    rows.loc[rows.id.eq("first"), "update_annotation"] = "add"
    destination = tmp_path / "written.xml"
    write_reaction_annotations(enriched_model, rows, destination)
    assert enriched_model.read_bytes() == before
    doc = load_model(destination)
    assert "ec-code/2.7.1.1" in doc.getModel().getReaction("first").getAnnotationString()
    assert "kegg.compound/C00008" in doc.getModel().getSpecies("b").getAnnotationString()


def test_enrichment_fallback_and_confirmed_target_derived():
    from core.reaction.query_enrichment import ECClaim, Participant, ReactionContext

    excluded = ECClaim("1.2.3.4", "reaction_cvterm", "", "confirmed_target_derived", "")
    context = ReactionContext((Participant("s", "reactant", 2, compounds=("C00001",)),), (excluded,))
    assert context.retrieval_queries("baseline") == (
        "baseline\nMapped compounds: s [reactant; stoichiometry=2; KEGG-compound=C00001]", "baseline")
    assert context.selector_target("baseline") == "baseline"
    assert ReactionContext().retrieval_queries("baseline") == ("baseline", "baseline")
    with pytest.raises(TypeError, match="query_enrichment"):
        retrieval.RetrievalResources("fixture", "fixture", query_enrichment="baseline")


def test_chebi_in_species_identifier_is_removed_from_canonical_target():
    from core.reaction.query_enrichment import Participant, ReactionContext

    context = ReactionContext((Participant("s_CHEBI_123", "reactant", 1, canonical="water"),))
    target = context.selector_target("Equation: s_CHEBI_123 => b")
    assert "CHEBI_123" not in target
    assert '"species":"s_"' in target


def test_q2_falls_back_when_canonical_name_cannot_be_placed():
    from core.reaction.compact_query import compact_query

    original = "Equation: 2 a => b\nParticipants: a [species=a]; b [species=b]"
    assert compact_query(original, "Canonical metabolites: unknown [reactant; stoichiometry=2; canonical=water]") == original


@pytest.mark.parametrize("labels,mapping,want_dense,want_lexical", [
    ({}, {"CHEBI:123": ["C00002"]}, False, True),
    ({"123": "adenosine triphosphate"}, {}, True, False),
    ({}, {}, False, False),
])
def test_enrichment_handles_independently_missing_mappings(enriched_model, monkeypatch, labels, mapping, want_dense, want_lexical):
    from core.reaction import query_enrichment

    monkeypatch.setattr(query_enrichment, "load_chemical_resources", lambda: (labels, mapping, {}))
    original = build_queries(enriched_model)[1]
    query = original["query_enrichment"]
    assert ("adenosine triphosphate" in query["dense_query"]) == want_dense
    assert ("C00002" in query["bm25_query"]) == want_lexical
    assert "Reaction enzymes:" in query["bm25_query"]
    assert ("Canonical names" in original["query"]) == want_dense
    assert "C00002" not in original["query"]


def test_request_identity_covers_target_instructions_and_ordered_evidence(monkeypatch):
    assert grounded.SYSTEM_INSTRUCTIONS.endswith(
        "Abstain if the target represents an artificial sink, demand, exchange, or bookkeeping reaction rather than "
        "a specific biochemical transformation. This includes reactions that represent unspecified consumption or "
        "production of a species using artificial placeholder participants."
    )
    evidence = TinyRetriever().retrieve("ATP")
    base = grounded.provider_payload("ATP => ADP", evidence)
    changed_target = grounded.provider_payload("2 ATP => ADP", evidence)
    changed_evidence = grounded.provider_payload("ATP => ADP", list(reversed(evidence)))
    monkeypatch.setattr(grounded, "SYSTEM_INSTRUCTIONS", grounded.SYSTEM_INSTRUCTIONS + " Fixture.")
    changed_instructions = grounded.provider_payload("ATP => ADP", evidence)
    assert len({grounded.digest(body) for body in (base, changed_target, changed_evidence, changed_instructions)}) == 4


def test_deep_payload_diff_detects_order_settings_and_numerical_drift():
    from scripts.verify_rrf_grounded import differences
    before = {"model": "gpt-6.1-terra", "evidence": [{"score": .01}, {"score": .02}]}
    after = {"model": "gpt-5.6", "evidence": [{"score": .02}, {"score": .01}]}
    assert {r["field"] for r in differences(before, after)} == {"/model", "/evidence/0/score", "/evidence/1/score"}


@pytest.mark.local_artifacts
def test_verified_encoder_cpu_fixture_when_installed():
    """Optional local resource test. No download; six tiny texts, not benchmark inference."""
    import os
    directory = os.environ.get("AAAIM_TEST_ENCODER_DIR")
    if not directory:
        pytest.skip("Set AAAIM_TEST_ENCODER_DIR to an explicitly installed selected archive")
    retrieval.verify_model_dir(directory)
    model, tokenizer = retrieval.load_encoder(directory, "cpu")
    obj = object.__new__(retrieval.ReactionRetriever)
    obj.resources = retrieval.RetrievalResources("unused", directory, device="cpu", batch_size=4)
    obj.model, obj.tokenizer = model, tokenizer
    fixture = json.loads((Path(directory) / "inference_fixture.json").read_text())
    q = obj.encode(fixture["queries"])
    d = obj.encode([x["text"] for x in fixture["documents"]])
    assert q.dtype == np.float32 and np.allclose(np.linalg.norm(q, axis=1), 1, atol=1e-6)
    ids = [x["id"] for x in fixture["documents"]]
    ranks = [[ids[i] for i in sorted(range(len(ids)), key=lambda i: (-float((d @ query)[i]), ids[i]))] for query in q]
    assert ranks == fixture["expected_rankings"]
    assert retrieval.load_encoder(directory, "cpu")[0] is model


def test_actual_sdk_transport_sends_complete_planned_body_without_retries(monkeypatch):
    import openai
    evidence = TinyRetriever().retrieve("ATP")
    expected = grounded.provider_payload("ATP", evidence)
    sent = []
    def handler(request):
        assert request.method == "POST" and request.url.path == "/v1/responses"
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"id": "resp_synthetic", "created_at": 0,
            "object": "response", **response()})
    monkeypatch.setattr(httpx.Client, "send", HTTPX_SEND)
    client = openai.OpenAI(api_key="synthetic-offline-key", max_retries=0,
                          http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    def factory(**kwargs):
        assert kwargs == {"max_retries": 0}
        return client
    monkeypatch.setattr(openai, "OpenAI", factory)
    try:
        actual = EXECUTE_PAYLOAD(expected)
        assert len(sent) == 1 and sent[0] == expected
        assert actual["usage"]["output_tokens"] == 100
    finally:
        client.close()


@pytest.mark.local_artifacts
@pytest.mark.slow
def test_full_catalog_cpu_public_dry_run_when_requested(enriched_model):
    """Opt-in actual selected retriever on synthetic unseen SBML; no benchmark data."""
    import os
    import torch
    if os.environ.get("AAAIM_TEST_FULL_CATALOG") != "1":
        pytest.skip("Explicit full-catalog CPU smoke test not requested")
    directory = os.environ["AAAIM_TEST_ENCODER_DIR"]
    threads = torch.get_num_threads()
    torch.set_num_threads(4)
    try:
        catalog = str(Path(__file__).resolve().parents[1] / "data/kegg/kegg_reaction_features.lzma")
        resources = retrieval.RetrievalResources(catalog, directory)
        result = annotate_model(str(enriched_model), annotate="reactions", reaction_method="rrf_grounded",
                                reaction_resources=resources, dry_run=True)
        assert result.metrics["provider_attempts"] == 0
        assert result.metrics["coverage"]["status_counts"] == {"exchange_skipped": 2, "planned": 1}
        planned = [a for a in result.reaction_evidence if a["result"]["status"] == "planned"]
        assert len(planned) == 1
        assert len(planned[0]["evidence"]) == 10
        assert planned[0]["retrieval_provenance"]["catalog_sha256"] == retrieval.CATALOG_SHA256
        assert "Reaction enzymes:" in result.reaction_evidence[1]["query_enrichment"]["bm25_query"]
        engine = retrieval.load_retriever(resources)
        assert len(engine.catalog) == 12312
        assert engine is retrieval.load_retriever(retrieval.RetrievalResources(catalog, directory))
    finally:
        torch.set_num_threads(threads)


# --- Grounded reaction default and rule-based deprecation ----------------------------------

ROOT = Path(__file__).resolve().parents[1]
LEGACY_NOTICE = "Rule-based KEGG reaction annotation"
SPECIES_TABLE = pd.DataFrame([{"id": "a", "annotation": "CHEBI:15422", "match_score": 1.0}])


def forbidden(*args, **kwargs):
    pytest.fail("unexpected call on this path")


def reaction_deprecations(record):
    return [w for w in record if issubclass(w.category, DeprecationWarning) and LEGACY_NOTICE in str(w.message)]


def recorded(call, *args, **kwargs):
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        result = call(*args, **kwargs)
    return result, reaction_deprecations(record)


@pytest.fixture
def no_legacy(monkeypatch):
    monkeypatch.setattr(reaction_workflow, "_run_kegg_annotation_workflow_rulebased", forbidden)
    monkeypatch.setattr(workflow, "_load_species_recommendations", forbidden)


@pytest.fixture
def legacy_calls(monkeypatch):
    calls = []
    def legacy(model_file, recommendations_df, **kwargs):
        calls.append({"model_file": model_file, "species": recommendations_df, **kwargs})
        return None
    monkeypatch.setattr(reaction_workflow, "_run_kegg_annotation_workflow_rulebased", legacy)
    monkeypatch.setattr(grounded, "annotate_grounded", forbidden)
    return calls


def species_stage_stub(monkeypatch, model_file, frame):
    """Replace only nested species-only calls; reaction calls run the real implementation."""
    real = workflow.annotate_single_model
    calls = []
    def stub(*args, **kwargs):
        if kwargs.get("annotate") != "species":
            return real(*args, **kwargs)
        calls.append(kwargs)
        result = AnnotationResult(frame, {"species_stub": True}, model_file=str(model_file), conversation_history=[],
            entities_to_evaluate=["a"], entity_type="chemical", database="chebi", method=kwargs["method"],
            llm_model=kwargs["llm_model"], top_k=3)
        result.species_recommendations_df = frame
        return result
    monkeypatch.setattr(workflow, "annotate_single_model", stub)
    return real, calls


def test_reaction_method_resolution_is_separate_from_species_method():
    resolve = workflow._resolve_reaction_method
    assert resolve(None, "direct") == resolve(None, "rag") == "rrf_grounded"
    assert resolve(None, "rulebased") == "rulebased"
    assert resolve("rrf_grounded", "rulebased") == "rrf_grounded"
    assert resolve("rulebased", "rag") == "rulebased"
    with pytest.raises(ValueError, match="'rrf_grounded' \\(default\\) or 'rulebased' \\(deprecated\\)"):
        resolve("rag", "direct")


@pytest.mark.parametrize("scope", [{"annotate": "reactions"}, {"annotate": "both"}, {"entity_type": "reaction"},
                                   {"annotate": "reactions", "reaction_method": "rrf_grounded"},
                                   {"annotate": "both", "reaction_method": "rrf_grounded", "method": "rulebased"}])
def test_omitted_or_explicit_grounded_selects_grounded_dry_run(model_file, monkeypatch, no_legacy, scope):
    monkeypatch.setattr(workflow, "get_species_recommendations_direct", forbidden)
    result, warned = recorded(annotate_model, str(model_file), reaction_retriever=TinyRetriever(),
                              reaction_transport=forbidden, dry_run=True, **scope)
    assert not warned
    assert result.metrics["method"] == "rrf_grounded"
    assert result.metrics["configuration"]["model"] == "gpt-6.1-terra"
    assert result.metrics["provider_attempts"] == 0
    assert result.metrics["coverage"]["status_counts"] == {"exchange_skipped": 2, "planned": 1}
    if scope.get("annotate") == "both":
        assert result.metrics["species_stage"]["status"] == "skipped_dry_run"


def test_omitted_method_reactions_live_mocked_transport(model_file, no_legacy):
    bodies = []
    result, warned = recorded(annotate_model, str(model_file), annotate="reactions",
        reaction_retriever=TinyRetriever(), reaction_transport=lambda body: bodies.append(body) or response())
    assert not warned and len(bodies) == 1
    assert all(body["model"] == "gpt-6.1-terra" and body["max_output_tokens"] == 2048 for body in bodies)
    assert result.metrics["coverage"] == {"total_reactions": 3, "status_counts": {"exchange_skipped": 2, "selected": 1}}


def test_omitted_method_combined_runs_species_then_grounded(model_file, monkeypatch, no_legacy):
    frame = pd.DataFrame([{"id": "a", "annotation": "KEGG:C00001", "identity_status": "supported"}])
    real, species_calls = species_stage_stub(monkeypatch, model_file, frame)
    result, warned = recorded(real, str(model_file), annotate="both", predict_qualifiers=True,
        reaction_retriever=TinyRetriever(), reaction_transport=lambda body: response())
    assert not warned
    assert len(species_calls) == 1 and species_calls[0]["method"] == "direct"
    assert species_calls[0]["predict_qualifiers"] and "reaction_method" not in species_calls[0]
    # Model selection unchanged from the explicit grounded path: an omitted llm_model is GPT-6.1 Terra.
    assert species_calls[0]["llm_model"] == "gpt-6.1-terra"
    assert result.species_recommendations_df is frame
    assert result.metrics["species_stage"] == {"species_stub": True}
    assert "KEGG-compound=C00001" in result.reaction_evidence[1]["query"]


@pytest.mark.parametrize("entry", ["annotate_model", "annotate_single_model"])
@pytest.mark.parametrize("options,alias", [({"reaction_method": "rulebased"}, False),
                                           ({"method": "rulebased"}, True),
                                           ({"method": "rulebased", "reaction_method": "rulebased"}, False)])
def test_explicit_rulebased_reaches_legacy_and_warns_once(model_file, legacy_calls, entry, options, alias):
    call = annotate_model if entry == "annotate_model" else workflow.annotate_single_model
    (frame, metrics), warned = recorded(call, str(model_file), annotate="reactions",
        species_recommendations_df=SPECIES_TABLE, em_max_iterations=0, **options)
    assert frame.empty and metrics == {"error": "KEGG reaction annotation failed"}
    assert len(legacy_calls) == 1
    assert legacy_calls[0]["species"]["annotation"].tolist() == ["CHEBI:15422"]
    assert len(warned) == 1
    assert Path(warned[0].filename).resolve() == Path(__file__).resolve()
    message = str(warned[0].message)
    for text in ["reaction_method='rrf_grounded'", "reaction_resources=RetrievalResources",
                 "install_resources", "docs/rrf_grounded_api.md", "remains available on explicit request"]:
        assert text in message
    assert ("legacy alias" in message) == alias
    assert "removed in" not in message and "will be removed" not in message


def test_legacy_combined_warns_once_and_keeps_its_model_default(model_file, monkeypatch, legacy_calls):
    real, species_calls = species_stage_stub(monkeypatch, model_file, SPECIES_TABLE)
    result, warned = recorded(real, str(model_file), annotate="both", reaction_method="rulebased", em_max_iterations=0)
    assert len(warned) == 1
    assert len(species_calls) == 1 and species_calls[0]["llm_model"] == "gpt-4o-mini"
    assert len(legacy_calls) == 1
    assert result.metrics["reaction"] == {"error": "KEGG reaction annotation failed"}
    assert workflow._RULEBASED_WARNING_ISSUED.get() is False


@pytest.mark.parametrize("options", [{}, {"reaction_method": "rulebased"}, {"reaction_method": "rrf_grounded"}])
def test_species_only_unchanged_needs_no_reaction_resources_or_warning(model_file, monkeypatch, tmp_path, options):
    monkeypatch.setattr(grounded, "annotate_grounded", forbidden)
    monkeypatch.setattr(reaction_workflow, "_run_kegg_annotation_workflow_rulebased", forbidden)
    monkeypatch.setattr(retrieval, "load_retriever", forbidden)
    models = []
    def normalization(prompt, system_prompt, model=None, **kwargs):
        models.append(model)
        return {"role": "assistant", "content": 'a: "ATP"\nb: "ADP"\nunmapped: "unknown mixture"\nReason: synthetic'}
    monkeypatch.setattr(workflow, "query_llm_message", normalization)
    monkeypatch.setattr(workflow, "query_llm", lambda *a, **k: "")
    result, warned = recorded(annotate_model, str(model_file), save_to=str(tmp_path / "species"), **options)
    assert not warned
    assert models == ["gpt-4o-mini"]
    assert result.reaction_recommendations_df is None or result.reaction_recommendations_df.empty
    rows = result.recommendations_df
    assert {"a", "b"} <= set(rows.id)
    assert rows.loc[rows.id.eq("a"), "annotation"].str.startswith("CHEBI:").any()
    assert (tmp_path / "species_species.csv").exists()


def test_default_missing_resources_is_actionable_without_fallback(model_file, no_legacy, caplog):
    result, warned = recorded(annotate_model, str(model_file), annotate="reactions")
    assert not warned
    rows = result.recommendations_df
    assert result.metrics["coverage"]["status_counts"] == {"exchange_skipped": 2, "resource_error": 1}
    message = rows.loc[rows.status == "resource_error", "error"].item()
    for text in ["reaction_resources is required", "install_resources", "RetrievalResources(",
                 "docs/rrf_grounded_api.md", "never used as a fallback", "reaction_method='rulebased'"]:
        assert text in message
    assert result.metrics["provider_attempts"] == 0
    assert "Grounded reaction annotation could not start" in caplog.text


@pytest.mark.parametrize("catalog_bytes", [None, b"tampered catalog"])
def test_default_combined_invalid_resources_block_species_spending(model_file, monkeypatch, no_legacy, tmp_path, catalog_bytes):
    monkeypatch.setattr(workflow, "get_species_recommendations_direct", forbidden)
    monkeypatch.setattr(workflow, "query_llm_message", forbidden)
    catalog = tmp_path / "catalog.lzma"
    if catalog_bytes is not None:
        catalog.write_bytes(catalog_bytes)
    resources = retrieval.RetrievalResources(str(catalog), str(tmp_path / "missing_encoder"))
    result, warned = recorded(annotate_model, str(model_file), annotate="both",
                              reaction_resources=resources, save_to=str(tmp_path / "out"))
    assert not warned
    assert result.metrics["coverage"]["status_counts"] == {"exchange_skipped": 2, "resource_error": 1}
    errors = result.recommendations_df.set_index("status").error
    assert errors.at["resource_error"].startswith("Invalid reaction_resources")
    assert errors.loc["exchange_skipped"].isna().all()
    assert result.metrics["species_stage"]["status"] == "skipped_resource_error"
    assert result.metrics["provider_attempts"] == 0


def test_direct_legacy_workflow_entry_point_warns_once_and_delegates(monkeypatch):
    calls = []
    monkeypatch.setattr(reaction_workflow, "_run_kegg_annotation_workflow_rulebased",
                        lambda *a, **k: calls.append((a, k)) or "legacy result")
    result, warned = recorded(reaction_workflow.run_kegg_annotation_workflow_rulebased, "m.xml", "table", em=1)
    assert result == "legacy result" and calls == [(("m.xml", "table"), {"em": 1})]
    assert len(warned) == 1 and "legacy alias" not in str(warned[0].message)


def test_reaction_curation_uses_legacy_implementation_without_annotation_warning(model_file, monkeypatch):
    doc = load_model(model_file)
    term = libsbml.CVTerm(libsbml.BIOLOGICAL_QUALIFIER)
    term.setBiologicalQualifierType(libsbml.BQB_IS)
    term.addResource("http://identifiers.org/chebi/CHEBI:15422")
    doc.getModel().getSpecies("a").addCVTerm(term)
    libsbml.writeSBMLToFile(doc, str(model_file))
    calls = []
    monkeypatch.setattr(reaction_workflow, "_run_kegg_annotation_workflow_rulebased", lambda **k: calls.append(k))
    (frame, metrics), warned = recorded(reaction_workflow.curate_reactions_kegg_rulebased, str(model_file), {}, {}, [])
    assert frame.empty and metrics == {"error": "Rulebased KEGG reaction curation failed"}
    assert len(calls) == 1 and not warned


def test_importing_public_and_legacy_modules_does_not_warn():
    code = textwrap.dedent(f"""
        import warnings
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            import core
            from core import annotate_model, annotate_single_model, curate_model
            from core.reaction.annotation_workflow import run_kegg_annotation_workflow_rulebased
        print(sum({LEGACY_NOTICE!r} in str(w.message) for w in record))
    """)
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert out.stdout.strip().splitlines()[-1] == "0"


def test_grounded_cli_example_forwards_method_and_always_dry_runs(monkeypatch):
    spec = importlib.util.spec_from_file_location("grounded_reactions_example", ROOT / "examples" / "grounded_reactions.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    captured = []
    class Result:
        reaction_recommendations_df = pd.DataFrame(columns=["id", "status", "annotation"])
        metrics = {"coverage": {}}
    monkeypatch.setattr(module, "annotate_model", lambda model, **kwargs: captured.append((model, kwargs)) or Result())
    for extra, scope in [([], "reactions"), (["--both"], "both")]:
        monkeypatch.setattr(sys, "argv", ["grounded_reactions.py", "unseen.xml", "--encoder", "enc", *extra])
        module.main()
        model, kwargs = captured[-1]
        assert model == "unseen.xml" and kwargs["annotate"] == scope
        assert kwargs["reaction_method"] == "rrf_grounded" and kwargs["dry_run"] is True
        assert kwargs["reaction_resources"] == retrieval.RetrievalResources(
            "data/kegg/kegg_reaction_features.lzma", "enc", device="cpu")


def test_legacy_example_opts_in_explicitly():
    tree = ast.parse((ROOT / "examples" / "kegg_rulebased_annotation_example.py").read_text(encoding="utf-8"))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and getattr(node.func, "id", None) == "annotate_model"]
    assert calls and all(any(k.arg == "reaction_method" and k.value.value == "rulebased" for k in call.keywords)
                         for call in calls)

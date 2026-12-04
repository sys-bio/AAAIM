"""Experimental policy and audit helpers. The production extractor is read-only."""
from dataclasses import asdict, replace
from urllib.parse import unquote

import libsbml

from core.reaction.query_enrichment import EC_COMPLETE, EC_MARKED, EC_PARTIAL, EC_URI, EC_VARIABLE, ECClaim, extract_context

POLICIES = {
    "P0": {"enabled": False, "reaction": [], "modifier": []},
    "P1": {"enabled": True, "ignore_qualifier": True},
    "P2": {"enabled": True, "reaction": ["is", "isVersionOf"], "modifier": ["is", "isVersionOf"]},
    "P3": {"enabled": True, "reaction": ["is", "isVersionOf"], "modifier": ["is", "isVersionOf", "hasProperty"]},
    "P4": {"enabled": True, "minimal": True},
}
BIO = "http://biomodels.net/biology-qualifiers/"
MODEL = "http://biomodels.net/model-qualifiers/"
RDF = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}"


def eligible(claim, family, policy):
    settings = POLICIES[policy]
    if not claim.eligible or not settings["enabled"]:
        return False
    if settings.get("minimal"):
        return True
    if claim.source.startswith("local_"):
        return False
    if settings.get("ignore_qualifier") or not claim.source.endswith("_cvterm"):
        return True
    source = "modifier" if claim.source == "modifier_cvterm" else "reaction"
    return family == "biological" and claim.qualifier in settings[source]


def q_claims(claims, policy):
    return tuple(replace(claim, eligible_source=eligible(claim, family, policy)) for claim, family in claims)


def raw_cv(entity):
    """Read RDF qualifier namespace independently of libSBML's biological accessor."""
    for annotation in (rdf for node in entity if node.tag.rsplit("}", 1)[-1] == "annotation" for rdf in node):
        if annotation.tag != RDF + "RDF":
            continue
        for description in annotation:
            for node in description:
                namespace, _, label = node.tag.rpartition("}")
                ns = namespace.lstrip("{").replace("https://", "http://")
                family = "biological" if ns == BIO else "model" if ns == MODEL else "unknown"
                for resource in node.iter():
                    raw = resource.get(RDF + "resource", "")
                    match = EC_URI.fullmatch(unquote(raw))
                    if match:
                        yield match[1], raw, family, label
            raw = description.get(RDF + "resource", "")
            if match := EC_URI.fullmatch(unquote(raw)):
                yield match[1], raw, "absent", ""


def native_claims(model, reaction):
    # This adapter only inventories ECs. Empty chemical evidence cannot affect them.
    empty = {"name": "", "chebi": [], "kegg_compound": [], "conflicting_identifiers": []}
    involved = {ref.getSpecies(): empty for ref in
                (*reaction.getListOfReactants(), *reaction.getListOfProducts())}
    context = extract_context(model, reaction, involved, {}, {})
    entities = {reaction.getId(): reaction}
    entities.update((ref.getSpecies(), model.getSpecies(ref.getSpecies())) for ref in reaction.getListOfModifiers())
    cv = {}
    for uid, item in entities.items():
        for term in item.getCVTerms() or ():
            family = {libsbml.BIOLOGICAL_QUALIFIER: "biological",
                      libsbml.MODEL_QUALIFIER: "model"}.get(term.getQualifierType(), "unknown")
            label = (libsbml.ModelQualifierType_toString(term.getModelQualifierType()) if family == "model"
                     else libsbml.BiolQualifierType_toString(term.getBiologicalQualifierType()))
            for i in range(term.getNumResources()):
                accessor = libsbml.BiolQualifierType_toString(term.getBiologicalQualifierType())
                cv[uid, term.getResourceURI(i), accessor] = (family, label or "")
    for claim in context.ec_claims:
        family, qualifier = cv.get((claim.associated_id, claim.raw, claim.qualifier),
                                   ("not_applicable", claim.qualifier))
        yield replace(claim, qualifier=qualifier), family


def minimal_claims(model, reaction, xml_entities, existing):
    """Extend the common frozen projection with explicit local evidence only."""
    known = {(claim.associated_id, claim.ec, claim.raw) for claim, _ in existing}
    confirmed = {(claim.associated_id, claim.ec) for claim, _ in existing
                 if claim.provenance == "confirmed_target_derived"}
    rid = reaction.getId()
    associations = [(rid, "reaction", reaction)]
    for role, refs in (("reactant", reaction.getListOfReactants()),
                       ("product", reaction.getListOfProducts()),
                       ("modifier", reaction.getListOfModifiers())):
        associations.extend((ref.getSpecies(), role, model.getSpecies(ref.getSpecies())) for ref in refs)
    for uid, role, entity in associations:
        # Read the species' own RDF, rather than any model-level or unrelated annotations.
        evidence = [(ec, uri, family, label, "cvterm") for ec, uri, family, label in raw_cv(xml_entities[uid])]
        for field, text in (("name", entity.getName()), ("id", uid)):
            if encoded := EC_VARIABLE.match(text):
                codes = [".".join(encoded.groups())]
            elif EC_COMPLETE.fullmatch(text) or EC_PARTIAL.fullmatch(text):
                codes = [text]
            else:
                codes = [m[1].rstrip(".") for m in EC_MARKED.finditer(text)]
            evidence.extend((ec, text, "not_applicable", "", field) for ec in codes)
        for ec, raw, family, label, source in evidence:
            if (uid, ec, raw) in known or (role == "reaction" and source != "cvterm"
                                          and any(c.ec == ec and c.associated_id == uid and
                                                  c.source == "reaction_" + source for c, _ in existing)):
                continue
            provenance = "confirmed_target_derived" if (uid, ec) in confirmed else "uncertain_provenance"
            scope = "reaction" if role == "reaction" else "species"
            yield ECClaim(ec, f"local_{scope}_{source}", uid, provenance, raw, uid, role,
                          qualifier=label), family


def inventory_rows(key, split, cluster, origin, claims, policy_scope):
    for claim, family in claims:
        same = [other for other, _ in claims if other.ec == claim.ec]
        yield {"model_id": key[0], "reaction_id": key[1], "split": split, "cluster_id": cluster,
               "origin": origin, "policy_scope": policy_scope,
               "historical_qualifier": "",
               "source_entity_type": "reaction" if claim.source.startswith(("reaction", "local_reaction")) else "species",
               **asdict(claim), "qualifier_family": family, "syntax": claim.syntax,
               "current_eligibility": eligible(claim, family, "P1"), "duplicate_ec_evidence": len(same) > 1,
               "same_ec_other_source": any((x.source, x.associated_id) != (claim.source, claim.associated_id)
                                           for x in same),
               **{policy: eligible(claim, family, policy) for policy in POLICIES}}

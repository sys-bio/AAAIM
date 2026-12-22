"""Reaction-local evidence and serialization for retrieval and selection."""
from dataclasses import dataclass
from functools import lru_cache
import json
import re
from urllib.parse import unquote

import libsbml

from .retrieval import redact, sha256
from .compact_query import compact_query


LEXICAL_QUERY_VERSION = "phase3e-p1-no-chebi-v1"
DENSE_QUERY_VERSION = "phase3e-q2-no-chebi-v1"
TARGET_VERSION = "phase3e-grounded-target-v1"
CHEBI_ACCESSION = re.compile(r"(?<![A-Za-z0-9])CHEBI[:_]\d+(?![A-Za-z0-9])", re.I)
CHEBI_FIELD = r"ChEBI=CHEBI:\d+(?:,CHEBI:\d+)*"
EC_COMPLETE = re.compile(r"[1-7](?:\.[0-9]+){3}")
EC_PARTIAL = re.compile(r"[1-7](?:\.(?:[0-9]+|-)){3}")
EC_MARKED = re.compile(r"(?<![a-z0-9])EC(?:\s*[:=]\s*|\s+|_)?([0-9][0-9.\-A-Za-z]*)", re.I)
EC_VARIABLE = re.compile(r"^EC([0-9]+)p([0-9]+)p([0-9]+)p([0-9]+)(?:_|etc|$)")
EC_URI = re.compile(r"^(?:https?://identifiers\.org/|urn:miriam:)?(?:ec-code|ec)[/:]([^/?#]+)$", re.I)
REACTION_ROLES = {"reaction_cvterm": "annotation", "reaction_name": "explicit_name",
                  "reaction_id": "explicit_id"}
EC_SOURCES = {"reaction_cvterm": "reaction annotation", "reaction_name": "explicit EC in reaction name",
              "reaction_id": "explicit EC in reaction identifier", "modifier_cvterm": "SBML modifier annotation",
              "enzyme_variable": "SBML associated species identifier"}


def without_chebi(text):
    """Remove serialized accessions after chemical resolution and formatting."""
    text = re.sub(r" \[" + CHEBI_FIELD + r"\]", "", text)
    text = re.sub(r"(\[)" + CHEBI_FIELD + r"; ", r"\1", text)
    text = re.sub(r"; " + CHEBI_FIELD + r"(?=; |\])", "", text)
    return CHEBI_ACCESSION.sub("", text)


def compact_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


@dataclass(frozen=True)
class Participant:
    species_id: str
    role: str
    stoichiometry: float | None
    compartment: str = ""
    canonical: str = ""
    compounds: tuple = ()
    mapped_alternatives: tuple = ()
    ambiguous: bool = False
    conflict: bool = False


@dataclass(frozen=True)
class ECClaim:
    ec: str
    source: str
    associated_id: str
    provenance: str
    raw: str
    entity: str = "reaction"
    role_label: str = "role=annotation"
    eligible_source: bool = True
    qualifier: str = ""

    @property
    def syntax(self):
        if EC_COMPLETE.fullmatch(self.ec):
            return "complete"
        if EC_PARTIAL.fullmatch(self.ec) and "-" in self.ec:
            return "incomplete"
        return "malformed"

    @property
    def eligible(self):
        return (self.eligible_source and self.syntax == "complete"
                and self.provenance != "confirmed_target_derived")


@dataclass(frozen=True)
class ReactionContext:
    participants: tuple = ()
    ec_claims: tuple = ()

    def suffixes(self):
        lines = {}
        for flag, label, attribute in (
            ("A", "Canonical metabolites", "canonical"),
            ("B", "Mapped compounds", "KEGG-compound"),
        ):
            entries = []
            for item in self.participants:
                value = item.canonical if flag == "A" else ",".join(item.compounds)
                if value and item.stoichiometry is not None:
                    entries.append(f"{item.species_id} [{item.role}; "
                                   f"stoichiometry={item.stoichiometry:g}; {attribute}={value}]")
            if entries:
                lines[flag] = label + ": " + "; ".join(entries)
        claims = sorted((claim for claim in self.ec_claims if claim.eligible),
                        key=lambda c: (tuple(REACTION_ROLES).index(c.source) if c.source in REACTION_ROLES else 3,
                                       tuple(map(int, c.ec.split(".")))))
        entries = {}
        for claim in claims:
            entries.setdefault(claim.ec, f"{claim.entity} [{claim.role_label}; EC={claim.ec}]")
        if entries:
            lines["C"] = "Reaction enzymes: " + "; ".join(entries.values())
        return {flag: redact(line) for flag, line in lines.items()}

    def retrieval_queries(self, baseline):
        suffixes = self.suffixes()
        lexical = baseline + "".join("\n" + suffixes[flag] for flag in ("B", "C") if flag in suffixes)
        return without_chebi(lexical), without_chebi(compact_query(baseline, suffixes.get("A", "")))

    def selector_target(self, baseline):
        target = without_chebi(baseline)
        names = {p.species_id: p.canonical for p in self.participants
                 if p.canonical and p.stoichiometry is not None and not p.ambiguous and not p.conflict}
        if names:
            records = [{"species": without_chebi(sid), "name": without_chebi(redact(name))}
                       for sid, name in sorted(names.items())]
            target += "\nCanonical names from supplied species annotations\n" + compact_json(records)
        claims = set()
        for claim in self.ec_claims:
            if not claim.eligible:
                continue
            role = "reaction" if claim.source in REACTION_ROLES else claim.role_label
            record = {"ec": claim.ec, "source": EC_SOURCES[claim.source], "association": role}
            if role != "reaction":
                record["species"] = without_chebi(redact(claim.associated_id))
            claims.add(compact_json(record))
        if claims:
            target += ("\nReaction-associated EC support (historical origin unverified)\n["
                       + ",".join(sorted(claims)) + "]")
        return target


@lru_cache(maxsize=1)
def load_chemical_resources():
    from core.database_search import get_data_dir, load_chebi2kegg_dict, load_chebi_label_dict
    from utils.constants import REF_CHEBI2KEGG_COMPOUND, REF_CHEBI2LABEL

    paths = {"chebi_labels": get_data_dir() / "chebi" / REF_CHEBI2LABEL,
             "chebi_to_kegg": get_data_dir() / "kegg" / REF_CHEBI2KEGG_COMPOUND}
    loaders = {"chebi_labels": load_chebi_label_dict, "chebi_to_kegg": load_chebi2kegg_dict}
    values, provenance = {}, {}
    for key, path in paths.items():
        try:
            provenance[key] = {"sha256": sha256(path)}
            values[key] = loaders[key]()
        except FileNotFoundError:
            provenance[key] = {"status": "missing"}
            values[key] = {}
    return values["chebi_labels"], values["chebi_to_kegg"], provenance


def chemical_participant(species_id, role, stoichiometry, compartment, evidence, labels, mapping):
    chebi = evidence["chebi"]
    direct = evidence["kegg_compound"]
    mapped = mapping.get(chebi[0], ()) if len(chebi) == 1 else ()
    if isinstance(mapped, str):
        mapped = (mapped,)
    mapped = tuple(sorted({code for code in mapped if re.fullmatch(r"C[0-9]{5}", code)}))
    label = labels.get(chebi[0].split(":")[1], "") if len(chebi) == 1 else ""
    ambiguous = len(chebi) > 1 or len(direct) > 1 or len(mapped) > 1
    conflict = bool(evidence["conflicting_identifiers"] or
                    (direct and mapped and set(direct).isdisjoint(mapped)))
    normalized = lambda value: " ".join(value.casefold().split())
    canonical = label if not ambiguous and not conflict and normalized(label) != normalized(evidence["name"]) else ""
    additional = mapped if not direct and not ambiguous and not conflict else ()
    return Participant(species_id, role, stoichiometry, compartment, canonical, additional,
                       mapped, ambiguous, conflict)


def cv_ec(entity):
    for term in entity.getCVTerms() or ():
        for idx in range(term.getNumResources()):
            raw = term.getResourceURI(idx)
            match = EC_URI.search(unquote(raw))
            if match:
                qualifier = libsbml.BiolQualifierType_toString(term.getBiologicalQualifierType())
                yield match[1], raw, qualifier


def extract_context(model, reaction, species_evidence, labels, mapping):
    participants, claims = [], []
    for code, raw, qualifier in cv_ec(reaction):
        claims.append(ECClaim(code, "reaction_cvterm", reaction.getId(), "uncertain_provenance", raw,
                              qualifier=qualifier))
    for source, raw in (("reaction_name", reaction.getName()), ("reaction_id", reaction.getId())):
        codes = [match[1].rstrip(".") for match in EC_MARKED.finditer(raw)]
        encoded = EC_VARIABLE.match(raw)
        if encoded:
            codes = [".".join(encoded.groups())]
        for code in codes:
            claims.append(ECClaim(code, source, reaction.getId(), "uncertain_provenance",
                                  raw, role_label="role=" + REACTION_ROLES[source]))
    for role, refs in (("reactant", reaction.getListOfReactants()),
                       ("product", reaction.getListOfProducts()),
                       ("modifier", reaction.getListOfModifiers())):
        for ref in refs:
            sid = ref.getSpecies()
            species = model.getSpecies(sid)
            variable = EC_VARIABLE.match(sid)
            if role != "modifier" and not variable:
                stoich = None if ref.isSetStoichiometryMath() else ref.getStoichiometry()
                participants.append(chemical_participant(sid, role, stoich, species.getCompartment(),
                                                        species_evidence[sid], labels, mapping))
            if role == "modifier":
                for code, raw, qualifier in cv_ec(species):
                    claims.append(ECClaim(code, "modifier_cvterm", sid, "uncertain_provenance",
                                          raw, sid, "modifier", qualifier=qualifier))
            if variable and role in {"modifier", "reactant"}:
                claims.append(ECClaim(".".join(variable.groups()), "enzyme_variable", sid,
                                      "uncertain_provenance", sid, sid, role))
    return ReactionContext(tuple(participants), tuple(claims))

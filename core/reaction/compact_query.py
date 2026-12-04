"""Selected compact Q2 query text, ported from the frozen Phase 3D.7b serializer."""
import re

from .retrieval import redact

VERSION = "phase3d-q2-v1"
BLOCK = re.compile(r"(?:^|; )(.*?) \[species=([^;\]]+)((?:; (?:ChEBI|KEGG-compound)=[^\]]+)*)\]")
CANON = re.compile(r"(?:^|; )([^ ]+) \[(reactant|product); stoichiometry=([^;]+); canonical=(.+?)\]"
                   r"(?=; [^ ]+ \[(?:reactant|product);|$)")
IDENTIFIER = re.compile(r"; (ChEBI|KEGG-compound)=([^;]+)")


def compact_query(baseline, canonical_line):
    """Integrate accepted names into recognized records, preserving the original equation."""
    addition = canonical_line.removeprefix("Canonical metabolites: ")
    canonical = {match[1]: redact(match[4]) for match in CANON.finditer(addition)}
    equation, _, participants = baseline.partition("\nParticipants:")
    participants = participants.lstrip(" ")
    if not canonical:
        return baseline
    records, identities = [], set()
    for match in BLOCK.finditer(participants):
        name, species_id, identifiers = match.groups()
        identities.add(species_id)
        record = name
        if value := canonical.get(species_id):
            record += f" ({value})"
        fields = [] if name == species_id else [f"species={species_id}"]
        ids = list(IDENTIFIER.finditer(identifiers))
        for label in ("ChEBI", "KEGG-compound"):
            values = [value for item in ids if item[1] == label for value in item[2].split(",")]
            if values:
                fields.append(f"{label}={','.join(values)}")
        if fields:
            record += " [" + "; ".join(fields) + "]"
        records.append(record)
    if len(records) != participants.count("[species=") or canonical.keys() - identities:
        # A name whose participant record cannot be recognized stays outside
        # retrieval. Keep the original chemistry instead of appending Q1.
        return baseline
    return "Equation: " + equation.removeprefix("Equation:").strip() + "\nParticipants: " + "; ".join(records)

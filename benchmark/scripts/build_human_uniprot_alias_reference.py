"""Enrich the frozen human UniProt direct-search reference with retrieval aliases.

The accession universe, existing name order, and labels stay frozen. Only
protein names from the saved Swiss-Prot XML and gene names reached through an
explicit GeneID cross-reference are appended. This makes an A/B retrieval
comparison possible without changing the gold annotations or UniProt release.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import lzma
import pickle
from pathlib import Path
import shutil

from lxml import etree


ROOT = Path(__file__).resolve().parents[2]
NS = "{https://uniprot.org/uniprot}"
TAX_ID = "9606"


def _load(path: Path):
    with lzma.open(path, "rb") as handle:
        return pickle.load(handle)


def _save(path: Path, value) -> None:
    with lzma.open(path, "wb") as handle:
        pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _human_entry(entry) -> bool:
    return bool(entry.xpath(
        './u:organism/u:dbReference[@type="NCBI Taxonomy"][@id="9606"]',
        namespaces={"u": NS[1:-1]},
    ))


def build_reference(base_dir: Path, uniprot_xml: Path, ncbi_names_file: Path,
                    output_dir: Path) -> dict:
    base_dir = Path(base_dir)
    uniprot_xml = Path(uniprot_xml)
    ncbi_names_file = Path(ncbi_names_file)
    output_dir = Path(output_dir)
    if output_dir.resolve() == base_dir.resolve():
        raise ValueError("The augmented reference must be in a separate directory")
    base_names_file = base_dir / f"names2uniprot_tax{TAX_ID}.lzma"
    base_entries_file = base_dir / f"uniprot2names_tax{TAX_ID}.lzma"
    base_labels_file = base_dir / f"uniprot2label_tax{TAX_ID}.lzma"

    names_to_ids = _load(base_names_file)
    id_to_names = _load(base_entries_file)
    labels = _load(base_labels_file)
    ncbi_names = _load(ncbi_names_file)
    frozen_ids = set(id_to_names)
    additions = Counter()
    matched_entries = 0
    matched_gene_xrefs = 0

    for _, entry in etree.iterparse(str(uniprot_xml), events=("end",),
                                    tag=f"{NS}entry", huge_tree=True):
        try:
            if not _human_entry(entry):
                continue
            accession = entry.findtext(f"{NS}accession")
            if accession not in frozen_ids:
                continue
            matched_entries += 1
            existing = id_to_names[accession]
            existing_keys = {str(name).casefold() for name in existing}
            protein_names = [node.text for node in entry.xpath(
                './u:protein//u:fullName | ./u:protein//u:shortName',
                namespaces={"u": NS[1:-1]},
            ) if node.text]
            gene_ids = [node.get("id") for node in entry.xpath(
                './u:dbReference[@type="GeneID"]',
                namespaces={"u": NS[1:-1]},
            ) if node.get("id")]
            if gene_ids:
                matched_gene_xrefs += 1
            for source, aliases in (
                ("protein_name", protein_names),
                ("gene_cross_reference", (
                    name for gene_id in gene_ids
                    for name in ncbi_names.get(gene_id, [])
                )),
            ):
                for raw in aliases:
                    name = str(raw).strip()
                    key = name.casefold()
                    if not name or key in existing_keys:
                        continue
                    existing.append(name)
                    existing_keys.add(key)
                    lookup_key = name.lower()
                    hits = names_to_ids.setdefault(lookup_key, [])
                    if accession not in hits:
                        hits.append(accession)
                    additions[source] += 1
        finally:
            entry.clear()
            while entry.getprevious() is not None:
                del entry.getparent()[0]

    if matched_entries < 19000:
        raise RuntimeError(
            f"Only {matched_entries} frozen human accessions matched the XML; "
            "check the saved Swiss-Prot source before using this reference"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    names_file = output_dir / base_names_file.name
    entries_file = output_dir / base_entries_file.name
    labels_file = output_dir / base_labels_file.name
    _save(names_file, names_to_ids)
    _save(entries_file, id_to_names)
    shutil.copyfile(base_labels_file, labels_file)
    assert _load(labels_file) == labels
    manifest = {
        "tax_id": TAX_ID,
        "comparison": "frozen accession and label universe; added retrieval aliases only",
        "uniprot_xml": str(uniprot_xml.resolve()),
        "uniprot_xml_size_bytes": uniprot_xml.stat().st_size,
        "uniprot_xml_sha256": _sha256(uniprot_xml),
        "ncbi_names_file": str(ncbi_names_file.resolve()),
        "ncbi_names_sha256": _sha256(ncbi_names_file),
        "base_files_sha256": {
            path.name: _sha256(path)
            for path in (base_names_file, base_entries_file, base_labels_file)
        },
        "output_files_sha256": {
            path.name: _sha256(path)
            for path in (names_file, entries_file, labels_file)
        },
        "frozen_accessions": len(frozen_ids),
        "matched_xml_entries": matched_entries,
        "entries_with_geneid_xrefs": matched_gene_xrefs,
        "added_aliases": dict(additions),
        "search_names_after": len(names_to_ids),
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, default=ROOT / "data" / "uniprot")
    parser.add_argument("--uniprot-xml", type=Path,
                        default=ROOT.parent / "Data" / "uniprot" / "uniprot_sprot.xml")
    parser.add_argument("--ncbi-names", type=Path,
                        default=ROOT / "data" / "ncbigene" /
                        "ncbigene2names_tax9606_protein-coding.lzma")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "data" / "uniprot" / "human_alias_enriched")
    args = parser.parse_args()
    print(json.dumps(build_reference(args.base_dir, args.uniprot_xml,
                                     args.ncbi_names, args.output_dir), indent=2))


if __name__ == "__main__":
    main()

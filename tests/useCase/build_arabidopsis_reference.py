"""Build taxon 3702 direct-search dictionaries for the plant-clock use case.

NCBI Gene comes from the project's saved All_Data.gene_info.gz snapshot;
reviewed UniProtKB proteins come from the official UniProt REST search API.
"""

from __future__ import annotations

from collections import defaultdict
import csv
import gzip
import json
import lzma
import pickle
from pathlib import Path
import re

import requests


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT.parent / "Data" / "ncbi" / "All_Data.gene_info.gz"
OUT = ROOT / "data"
TAX_ID = "3702"


def save(path: Path, data):
    with lzma.open(path, "wb") as handle:
        pickle.dump(data, handle, protocol=pickle.HIGHEST_PROTOCOL)


def ncbi_reference():
    names_to_ids = defaultdict(list)
    id_to_names = {}
    id_to_label = {}
    with gzip.open(SOURCE, "rt", errors="replace") as handle:
        for line in handle:
            if not line.startswith(f"{TAX_ID}\t"):
                continue
            columns = line.rstrip("\n").split("\t")
            if len(columns) < 10 or columns[9] != "protein-coding":
                continue
            gene_id, symbol = columns[1:3]
            names = [symbol] + (columns[4].split("|") if columns[4] != "-" else [])
            names = list(dict.fromkeys(name.strip() for name in names if name.strip() and name != "-"))
            id_to_label[gene_id] = symbol
            id_to_names[gene_id] = names
            for name in names:
                key = name.lower()
                if gene_id not in names_to_ids[key]:
                    names_to_ids[key].append(gene_id)
    if not id_to_label:
        raise RuntimeError("No Arabidopsis protein-coding genes found in local NCBI snapshot")
    destination = OUT / "ncbigene"
    save(destination / f"names2ncbigene_tax{TAX_ID}_protein-coding.lzma", dict(names_to_ids))
    save(destination / f"ncbigene2names_tax{TAX_ID}_protein-coding.lzma", id_to_names)
    save(destination / f"ncbigene2label_tax{TAX_ID}_protein-coding.lzma", id_to_label)
    return {"genes": len(id_to_label), "search_names": len(names_to_ids),
            "source": str(SOURCE), "source_size_bytes": SOURCE.stat().st_size}


def uniprot_reference():
    source_fields = "accession,gene_primary,gene_names,protein_name,xref_geneid"
    params = {
        "query": f"organism_id:{TAX_ID} AND reviewed:true",
        "fields": source_fields,
        "format": "tsv", "size": 500,
    }
    url = "https://rest.uniprot.org/uniprotkb/search"
    session = requests.Session()
    rows = []
    page = 0
    while url:
        response = session.get(url, params=params if page == 0 else None, timeout=60)
        response.raise_for_status()
        data = list(csv.DictReader(response.text.splitlines(), delimiter="\t"))
        rows.extend(data)
        page += 1
        link = response.headers.get("Link", "")
        match = re.search(r"<([^>]+)>; rel=\"next\"", link)
        url = match.group(1) if match else None
        params = None
        print(f"UniProt page {page}: {len(rows)} entries", flush=True)
    if not rows:
        raise RuntimeError("No reviewed Arabidopsis UniProt entries returned")
    names_to_ids = defaultdict(list)
    id_to_names = {}
    id_to_label = {}
    ncbi_names_path = OUT / "ncbigene" / f"ncbigene2names_tax{TAX_ID}_protein-coding.lzma"
    with lzma.open(ncbi_names_path, "rb") as handle:
        ncbi_names = pickle.load(handle)
    entries_with_geneid_aliases = 0
    for row in rows:
        accession = row["Entry"].strip()
        primary = row["Gene Names (primary)"].strip()
        gene_names = row["Gene Names"].split()
        protein_description = row["Protein names"]
        protein_names = [
            re.sub(r"\s*\([^()]*\)", "", protein_description).strip(),
            *[name.strip() for name in re.findall(r"\(([^()]*)\)", protein_description)],
        ]
        # A reviewed protein may be labeled APRR5 in UniProt while the SBML
        # and NCBI Gene use PRR5. Add names from an explicit GeneID cross-ref
        # as retrieval aliases; this does not select or overwrite an accession.
        gene_ids = re.findall(r"\b\d+\b", row.get("GeneID", ""))
        crossref_names = [name for gene_id in gene_ids for name in ncbi_names.get(gene_id, [])]
        if crossref_names:
            entries_with_geneid_aliases += 1
        names = list(dict.fromkeys(
            x for x in [primary, *gene_names, *protein_names, *crossref_names] if x
        ))
        id_to_label[accession] = primary or (names[0] if names else accession)
        id_to_names[accession] = names
        for name in names:
            key = name.lower()
            if accession not in names_to_ids[key]:
                names_to_ids[key].append(accession)
    destination = OUT / "uniprot"
    save(destination / f"names2uniprot_tax{TAX_ID}.lzma", dict(names_to_ids))
    save(destination / f"uniprot2names_tax{TAX_ID}.lzma", id_to_names)
    save(destination / f"uniprot2label_tax{TAX_ID}.lzma", id_to_label)
    return {"proteins": len(id_to_label), "search_names": len(names_to_ids),
            "source_url": "https://rest.uniprot.org/uniprotkb/search?query=organism_id%3A3702%20AND%20reviewed%3Atrue",
            "source_fields": source_fields,
            "entries_with_geneid_aliases": entries_with_geneid_aliases,
            "pages": page}


def main():
    summary = {"tax_id": TAX_ID, "ncbi": ncbi_reference(), "uniprot": uniprot_reference()}
    destination = Path(__file__).resolve().parent / "context" / "MODEL2512170002_reference_sources.json"
    destination.write_text(json.dumps(summary, indent=2) + "\n")
    print(destination, summary, flush=True)


if __name__ == "__main__":
    main()

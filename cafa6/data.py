"""Read CAFA tables and group identical model inputs before splitting."""

import csv
import hashlib
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

ARCHIVE_URL = (
    "https://huggingface.co/KawgKawgKawg/CAFA-6-Competition/resolve/"
    "1aa1caa89c22c1cfd04f00ebb640c44f55c1165a/cafa-6-protein-function-prediction.zip"
)
ARCHIVE_SHA256 = "eb1c59f26160a4ab748990a6117416e634276ac94903c9253c3467f54299261f"
DATA_FILES = (
    "Train/train_sequences.fasta", "Train/train_terms.tsv", "Train/train_taxonomy.tsv",
    "Train/go-basic.obo", "IA.tsv", "Test/testsuperset.fasta",
)
SPECIES = {
    "9606": "Homo sapiens",
    "10090": "Mus musculus",
    "3702": "Arabidopsis thaliana",
    "559292": "Saccharomyces cerevisiae",
    "10116": "Rattus norvegicus",
    "7227": "Drosophila melanogaster",
    "6239": "Caenorhabditis elegans",
    "7955": "Danio rerio",
}
ASPECTS = {
    "molecular_function": "MF",
    "biological_process": "BP",
    "cellular_component": "CC",
}
RESIDUES = frozenset("ACDEFGHIKLMNPQRSTVWYBXZUO")


def download(destination):
    destination = Path(destination)
    if all((destination / name).is_file() for name in DATA_FILES):
        return
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination.parent / "cafa6.zip"
    if not archive.is_file():
        partial = archive.with_suffix(".zip.part")
        with urlopen(ARCHIVE_URL, timeout=60) as response, partial.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
        partial.replace(archive)
    total = hashlib.sha256()
    with archive.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            total.update(chunk)
    if total.hexdigest() != ARCHIVE_SHA256:
        raise ValueError(f"Unexpected SHA-256 for {archive}")
    with ZipFile(archive) as source:
        for name in DATA_FILES:
            source.extract(name, destination)


def read_fasta(path):
    """Yield accession and sequence for UniProt and plain FASTA headers."""
    accession = None
    parts = []
    with Path(path).open(encoding="utf-8") as source:
        for line in source:
            line = line.strip()
            if line.startswith(">"):
                if accession is not None:
                    yield accession, "".join(parts)
                header = line[1:].split()
                if not header:
                    raise ValueError("FASTA header has no identifier")
                fields = header[0].split("|")
                accession = fields[1] if fields[0] in {"sp", "tr"} and len(fields) >= 3 else header[0]
                parts = []
            elif line:
                if accession is None:
                    raise ValueError("FASTA sequence occurs before the first header")
                parts.append(line)
    if accession is not None:
        yield accession, "".join(parts)


def model_input(sequence, max_length):
    return "".join(residue if residue in RESIDUES else "X"
                   for residue in sequence.upper()[:max_length])


@dataclass(frozen=True)
class Protein:
    accession: str
    taxon: str
    sequence: str
    source_length: int
    terms: frozenset


class Ontology:
    def __init__(self, obo, ia):
        self.aspect = {}
        self.name = {}
        self.parents = {}
        self.aliases = {}
        self.weights = {}
        with Path(ia).open(encoding="utf-8") as source:
            for term, weight in csv.reader(source, delimiter="\t"):
                self.weights[term] = float(weight)

        raw_terms = {}
        with Path(obo).open(encoding="utf-8") as source:
            for block in source.read().split("\n\n"):
                lines = block.splitlines()
                if not lines or lines[0] != "[Term]" or "is_obsolete: true" in lines:
                    continue
                fields = defaultdict(list)
                for line in lines[1:]:
                    key, _, value = line.partition(": ")
                    fields[key].append(value)
                term = fields["id"][0]
                self.aspect[term] = ASPECTS[fields["namespace"][0]]
                self.name[term] = fields["name"][0]
                self.aliases.update((alias, term) for alias in fields["alt_id"])
                raw_terms[term] = [value.split()[0] for value in fields["is_a"]]
                raw_terms[term].extend(
                    value.split()[1] for value in fields["relationship"]
                    if value.startswith("part_of ")
                )
        for term, parents in raw_terms.items():
            aspect = self.aspect[term]
            self.parents[term] = tuple(parent for parent in parents
                                       if self.aspect.get(parent) == aspect)

    @cache
    def closure(self, term):
        """Return the term and its same-branch is_a / part_of ancestors."""
        return frozenset({term}).union(*(self.closure(parent) for parent in self.parents[term]))

    def annotations(self, terms):
        return frozenset().union(*(self.closure(term) for term in terms))


def prepare(directory, ontology, max_length, seed, limit=None):
    train = Path(directory) / "Train"
    with (train / "train_taxonomy.tsv").open(encoding="utf-8") as source:
        taxa = dict(csv.reader(source, delimiter="\t"))
    labels = defaultdict(set)
    with (train / "train_terms.tsv").open(encoding="utf-8") as source:
        for item in csv.DictReader(source, delimiter="\t"):
            accession = item["EntryID"]
            if taxa.get(accession) in SPECIES:
                term = ontology.aliases.get(item["term"], item["term"])
                if term in ontology.aspect:
                    labels[accession].add(term)

    proteins = []
    groups = defaultdict(list)
    for accession, sequence in read_fasta(train / "train_sequences.fasta"):
        if labels.get(accession) and sequence:
            encoded = model_input(sequence, max_length)
            groups[encoded].append(Protein(
                accession, taxa[accession], encoded, len(sequence), frozenset(labels[accession])
            ))
    shuffled = sorted(groups.values(), key=lambda group: group[0].accession)
    random.Random(seed).shuffle(shuffled)
    if limit is not None:
        shuffled = shuffled[:limit]
    if len(shuffled) < 20:
        raise ValueError("The experiment requires at least 20 distinct model inputs")

    split_at = {"train": int(len(shuffled) * 0.70), "dev": int(len(shuffled) * 0.85)}
    partitions = {
        "train": shuffled[:split_at["train"]],
        "dev": shuffled[split_at["train"]:split_at["dev"]],
        "test": shuffled[split_at["dev"]:],
    }
    for name, partition in partitions.items():
        partitions[name] = [index for index in range(
            len(proteins), len(proteins) + sum(map(len, partition))
        )]
        proteins.extend(protein for group in partition for protein in group)
    return proteins, partitions


def training_vocabulary(gold, train_indices, ontology, terms_per_aspect, min_support):
    counts = Counter(term for index in train_indices for term in gold[index])
    vocabulary = []
    for aspect in ASPECTS.values():
        candidates = sorted(
            (term for term in counts if ontology.aspect[term] == aspect
             and counts[term] >= min_support and ontology.weights.get(term, 0) > 0),
            key=lambda term: (-counts[term], term),
        )
        if not candidates:
            raise ValueError(f"No sufficiently supported annotations in {aspect}")
        vocabulary.extend(candidates[:terms_per_aspect])
    priors = [counts[term] / len(train_indices) for term in vocabulary]
    return vocabulary, priors

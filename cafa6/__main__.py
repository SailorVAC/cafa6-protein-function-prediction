"""Download data, run the comparison, or predict from a FASTA file."""

import argparse
import csv
import json
from collections import Counter
from itertools import islice
from pathlib import Path
from time import perf_counter

from .data import ASPECTS, SPECIES, Ontology, download, model_input, prepare, read_fasta, training_vocabulary


def device_for(requested):
    import torch

    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable to PyTorch")
    return requested


def ontology_for(directory):
    return Ontology(directory / "Train" / "go-basic.obo", directory / "IA.tsv")


def write_csv(path, rows):
    rows = list(rows)
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def run(args):
    import numpy as np
    import torch

    from .evaluation import Evaluation, summarize
    from .model import MODEL_ID, MODEL_REVISION, embeddings, fit, probabilities, save_head
    from .plots import plots

    start = perf_counter()
    device = device_for(args.device)
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    ontology = ontology_for(args.data)
    proteins, splits = prepare(args.data, ontology, args.max_length, args.seed, args.limit)
    sequences = [protein.sequence for protein in proteins]
    gold = [ontology.annotations(protein.terms) for protein in proteins]
    vocabulary, priors = training_vocabulary(
        gold, splits["train"], ontology, args.terms_per_aspect, args.min_support
    )
    labels = np.zeros((len(proteins), len(vocabulary)), dtype=np.float32)
    label_columns = {term: index for index, term in enumerate(vocabulary)}
    for row, terms in enumerate(gold):
        labels[row, [label_columns[term] for term in terms if term in label_columns]] = 1
    print(f"{len(proteins):,} proteins, {len(vocabulary)} labels, device {device}", flush=True)

    embedding_start = perf_counter()
    features = embeddings(sequences, args.work, device, args.token_budget)
    embedding_seconds = perf_counter() - embedding_start
    train_start = perf_counter()
    head, history = fit(features, labels, splits, epochs=args.epochs, seed=args.seed, device=device)
    training_seconds = perf_counter() - train_start

    curves = {"frequency": {}, "esm2_mlp": {}}
    for split in ("dev", "test"):
        indices = splits[split]
        evaluation = Evaluation(ontology, vocabulary, [gold[index] for index in indices])
        model_scores = probabilities(head, features[indices])
        baseline_scores = np.broadcast_to(np.array(priors, dtype=np.float32), model_scores.shape)
        curves["frequency"][split] = evaluation.curves(baseline_scores)
        curves["esm2_mlp"][split] = evaluation.curves(model_scores)
    results = {name: summarize(curve["dev"], curve["test"]) for name, curve in curves.items()}

    species_counts = Counter(protein.taxon for protein in proteins)
    report = {
        "data": {
            "proteins": len(proteins),
            "distinct_model_inputs": len(set(sequences)),
            "truncated_proteins": sum(protein.source_length > args.max_length for protein in proteins),
            "median_sequence_length": float(np.median([p.source_length for p in proteins])),
            "split_proteins": {name: len(indices) for name, indices in splits.items()},
            "split_groups": {name: len({sequences[i] for i in indices}) for name, indices in splits.items()},
            "species": {SPECIES[taxon]: count for taxon, count in species_counts.most_common()},
            "labels": dict(Counter(ontology.aspect[term] for term in vocabulary)),
        },
        "run": {
            "seed": args.seed, "group_limit": args.limit,
            "max_length": args.max_length, "token_budget": args.token_budget,
            "terms_per_aspect": args.terms_per_aspect, "min_support": args.min_support,
            "epochs": args.epochs, "best_epoch": min(history, key=lambda row: row["dev_bce"])["epoch"],
            "model_id": MODEL_ID, "model_revision": MODEL_REVISION,
            "embedding_dimensions": int(features.shape[1]), "device": device,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "torch": torch.__version__, "embedding_seconds": round(embedding_seconds, 1),
            "training_seconds": round(training_seconds, 1), "elapsed_seconds": round(perf_counter() - start, 1),
        },
        "metrics": results,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_csv(args.output / "learning.csv", history)
    write_csv(args.output / "thresholds.csv", (
        {"model": name, "split": split, "aspect": aspect, **point}
        for name, variants in curves.items()
        for split, branches in variants.items()
        for aspect, curve in branches.items()
        for point in curve["points"]
    ))
    plots(args.output, report, history, curves)
    thresholds = {aspect: results["esm2_mlp"][aspect]["dev_optimal_threshold"] for aspect in ASPECTS.values()}
    save_head(head, vocabulary, thresholds, args.max_length, args.work / "checkpoint")
    for name, metrics in results.items():
        print(f"{name}: test Fmax {metrics['mean_local_fmax']:.4f}, "
              f"test F at dev thresholds {metrics['mean_test_at_dev_threshold']:.4f}", flush=True)


def predict(args):
    from .evaluation import Projection
    from .model import EmbeddingModel, load_head, probabilities

    if args.fasta.resolve() == args.output.resolve():
        raise ValueError("The input and output paths must be different")
    device = device_for(args.device)
    ontology = ontology_for(args.data)
    head, metadata = load_head(args.checkpoint, device)
    encoder = EmbeddingModel(device, args.token_budget)
    projections = {aspect: Projection(ontology, metadata["terms"], aspect) for aspect in ASPECTS.values()}
    entries = iter(read_fasta(args.fasta))
    if args.limit:
        entries = islice(entries, args.limit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_suffix(args.output.suffix + ".part")
    seen = set()
    written = 0
    report_at = 10000
    with partial.open("w", encoding="utf-8", newline="") as output:
        while batch := list(islice(entries, 512)):
            sequences = [model_input(sequence, metadata["max_length"]) for _, sequence in batch]
            for (accession, _), sequence in zip(batch, sequences):
                if not sequence or accession in seen:
                    raise ValueError(f"Duplicate identifier or empty sequence: {accession}")
                seen.add(accession)
            scores = probabilities(head, encoder.encode(sequences))
            predictions = [[] for _ in batch]
            for aspect, projection in projections.items():
                threshold = metadata["thresholds"][aspect]
                values = projection(scores)
                for row, column in zip(*(values >= threshold).nonzero()):
                    predictions[row].append((float(values[row, column]), projection.terms[column]))
            for (accession, _), items in zip(batch, predictions):
                ranked = sorted(items, key=lambda item: (-item[0], item[1]))
                for score, term in ranked[:1500]:
                    output.write(f"{accession}\t{term}\t{score:.3g}\n")
                    written += 1
            if len(seen) >= report_at:
                print(f"Predicted {len(seen):,} FASTA records", flush=True)
                report_at += 10000
    if not seen:
        raise ValueError("The FASTA file has no records")
    partial.replace(args.output)
    print(f"{written:,} associations for {len(seen):,} input proteins in {args.output}")


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("download", help="download and verify the CAFA 6 archive")
    experiment = commands.add_parser("run", help="train and evaluate both approaches")
    inference = commands.add_parser("predict", help="write a CAFA-format TSV from a FASTA file")
    for command in (fetch, experiment, inference):
        command.add_argument("--data", type=Path, default=Path("data/cafa6"))
    for command in (experiment, inference):
        command.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
        command.add_argument("--token-budget", type=positive, default=8192)
        command.add_argument("--limit", type=positive, help="maximum sequence groups or FASTA records")
    experiment.add_argument("--work", type=Path, default=Path("work"))
    experiment.add_argument("--output", type=Path, default=Path("results"))
    experiment.add_argument("--seed", type=int, default=42)
    experiment.add_argument("--epochs", type=positive, default=20)
    experiment.add_argument("--max-length", type=positive, default=1022)
    experiment.add_argument("--terms-per-aspect", type=positive, default=300)
    experiment.add_argument("--min-support", type=positive, default=8)
    inference.add_argument("--fasta", type=Path, required=True)
    inference.add_argument("--output", type=Path, required=True)
    inference.add_argument("--checkpoint", type=Path, default=Path("work/checkpoint"))
    args = parser.parse_args()
    if args.command == "download":
        download(args.data)
        print(f"Data ready in {args.data}")
    elif args.command == "run":
        if args.max_length > 1022:
            parser.error("--max-length must be at most 1022 for the selected ESM-2 model")
        run(args)
    else:
        predict(args)


if __name__ == "__main__":
    main()

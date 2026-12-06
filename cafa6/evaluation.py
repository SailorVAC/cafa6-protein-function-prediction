"""Information-accretion-weighted macro precision, recall and Fmax."""

import numpy as np

from .data import ASPECTS

THRESHOLDS = np.arange(1, 101, dtype=np.float32) / 100


class Projection:
    """Transfer a descendant's score to its ancestors by maximum."""

    def __init__(self, ontology, vocabulary, aspect):
        active = [(index, term) for index, term in enumerate(vocabulary)
                  if ontology.aspect[term] == aspect]
        terms = set().union(*(ontology.closure(term) for _, term in active))
        self.terms = sorted(term for term in terms if ontology.weights.get(term, 0) > 0)
        columns = {term: index for index, term in enumerate(self.terms)}
        self.transfers = [
            (index, [columns[ancestor] for ancestor in ontology.closure(term) if ancestor in columns])
            for index, term in active
        ]
        self.weights = np.asarray([ontology.weights[term] for term in self.terms], dtype=np.float32)

    def __call__(self, scores):
        result = np.zeros((len(scores), len(self.terms)), dtype=np.float32)
        for index, columns in self.transfers:
            result[:, columns] = np.maximum(result[:, columns], scores[:, [index]])
        return result


class Evaluation:
    def __init__(self, ontology, vocabulary, gold):
        self.inputs = {}
        for aspect in ASPECTS.values():
            projection = Projection(ontology, vocabulary, aspect)
            weights = projection.weights
            columns = {term: index for index, term in enumerate(projection.terms)}
            matching = np.zeros((len(gold), len(weights)), dtype=np.float32)
            totals = np.zeros(len(gold), dtype=np.float32)
            for row, terms in enumerate(gold):
                for term in terms:
                    if ontology.aspect[term] == aspect:
                        totals[row] += ontology.weights.get(term, 0)
                        if term in columns:
                            matching[row, columns[term]] = weights[columns[term]]
            eligible = totals > 0
            if not np.any(eligible):
                raise ValueError(f"Evaluation split has no positive-weight {aspect} annotations")
            totals = totals[eligible]
            matching = matching[eligible]
            coverage = (matching.sum(axis=1) / totals).mean().item()
            self.inputs[aspect] = projection, eligible, matching, totals, min(1.0, coverage)

    def curves(self, scores):
        result = {}
        for aspect, (projection, eligible, matching, totals, coverage) in self.inputs.items():
            predicted_scores = projection(scores[eligible])
            points = []
            for threshold in THRESHOLDS:
                selected = predicted_scores >= threshold
                predicted = np.einsum("ij,j->i", selected, projection.weights, optimize=False)
                matched = np.einsum("ij,ij->i", selected, matching, optimize=False)
                with_predictions = predicted > 0
                precision = 0.0
                if np.any(with_predictions):
                    precision = (matched[with_predictions] / predicted[with_predictions]).mean().item()
                recall = (matched / totals).mean().item()
                f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
                points.append({
                    "threshold": round(float(threshold), 2),
                    "precision": min(1.0, precision),
                    "recall": min(1.0, recall),
                    "f": min(1.0, f1),
                })
            result[aspect] = {"proteins": int(eligible.sum()), "ia_coverage": coverage, "points": points}
        return result


def summarize(dev, test):
    summary = {}
    for aspect in ASPECTS.values():
        dev_index = max(range(len(THRESHOLDS)), key=lambda index: dev[aspect]["points"][index]["f"])
        test_best = max(test[aspect]["points"], key=lambda point: point["f"])
        summary[aspect] = {
            "local_fmax": test_best["f"],
            "local_fmax_threshold": test_best["threshold"],
            "dev_optimal_threshold": dev[aspect]["points"][dev_index]["threshold"],
            "test_at_dev_threshold": test[aspect]["points"][dev_index],
            "test_proteins": test[aspect]["proteins"],
            "test_ia_coverage": test[aspect]["ia_coverage"],
        }
    summary["mean_local_fmax"] = float(np.mean([branch["local_fmax"] for branch in summary.values()]))
    summary["mean_test_at_dev_threshold"] = float(np.mean([
        summary[aspect]["test_at_dev_threshold"]["f"] for aspect in ASPECTS.values()
    ]))
    return summary

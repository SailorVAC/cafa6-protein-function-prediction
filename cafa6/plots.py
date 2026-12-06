"""Render the figures that accompany the measured results."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ASPECTS = ("MF", "BP", "CC")
COLORS = {"frequency": "#77889f", "esm2_mlp": "#087e80"}
NAMES = {"frequency": "Частоты GO", "esm2_mlp": "ESM-2 + MLP"}


def plots(destination, report, history, curves):
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False,
                         "axes.spines.right": False, "figure.dpi": 160})
    figure, axis = plt.subplots(figsize=(8.8, 4.4), layout="constrained")
    positions = np.arange(4)
    for offset, (model, metrics) in zip((-0.18, 0.18), report["metrics"].items()):
        values = [metrics[aspect]["local_fmax"] for aspect in ASPECTS] + [metrics["mean_local_fmax"]]
        bars = axis.bar(positions + offset, values, width=0.33, color=COLORS[model], label=NAMES[model])
        axis.bar_label(bars, fmt="%.3f", padding=4)
    axis.set(xticks=positions, xticklabels=[*ASPECTS, "Среднее"], ylabel="Взвешенная Fmax",
             ylim=(0, 1), title="Сравнение моделей на локальной тестовой выборке")
    axis.legend(frameon=False)
    figure.savefig(destination / "fmax.png")
    plt.close(figure)

    figure, axes = plt.subplots(1, 3, figsize=(12, 3.7), sharey=True, layout="constrained")
    for axis, aspect in zip(axes, ASPECTS):
        for model, data in curves.items():
            points = data["test"][aspect]["points"]
            axis.plot([point["threshold"] for point in points], [point["f"] for point in points],
                      color=COLORS[model], label=NAMES[model])
        axis.set(title=aspect, xlabel="Порог", xlim=(0, 1), ylim=(0, 1))
    axes[0].set_ylabel("Взвешенная F-мера")
    axes[-1].legend(frameon=False)
    figure.savefig(destination / "thresholds.png")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8.8, 4.4), layout="constrained")
    epochs = [row["epoch"] for row in history]
    for key, name, color in (("train_bce", "Обучение", "#77889f"), ("dev_bce", "Валидация", "#087e80")):
        axis.plot(epochs, [row[key] for row in history], label=name, color=color, linewidth=2)
    axis.axvline(report["run"]["best_epoch"], color="#14243a", alpha=0.4, linestyle="--")
    axis.set(xlabel="Эпоха", ylabel="BCE", title="Обучение классификатора")
    axis.legend(frameon=False)
    figure.savefig(destination / "learning.png")
    plt.close(figure)

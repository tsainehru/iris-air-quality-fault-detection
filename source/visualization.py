
import matplotlib.pyplot as pyplot
import numpy
import pandas

from source.config import FIGURE_DIR


class PlotFactory:
    def __init__(self):
        FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    def correlation_matrix(self, correlations):
        figure, axis = pyplot.subplots(figsize=(7, 6))
        image = axis.imshow(correlations, cmap="viridis", vmin=0, vmax=1)
        axis.set_xticks(range(len(correlations.columns)), correlations.columns, rotation=35, ha="right")
        axis.set_yticks(range(len(correlations.index)), correlations.index)
        for row in range(len(correlations.index)):
            for column in range(len(correlations.columns)):
                axis.text(column, row, f"{correlations.iloc[row, column]:.2f}", ha="center", va="center", color="white")
        figure.colorbar(image, ax=axis, label="Pearson correlation (2023 only)")
        return self._save(figure, "station_correlation_matrix.png")

    def event_timeseries(self, data, start, end, filename, title):
        selected = data[(data["TIMESTAMP"] >= start) & (data["TIMESTAMP"] <= end)]
        figure, axis = pyplot.subplots(figsize=(11, 5))
        for station in [column for column in data.columns if(column != "TIMESTAMP")]:
            axis.plot(selected["TIMESTAMP"], selected[station], label=station, linewidth=1.6)
        axis.set(title=title, xlabel="Time", ylabel="PM2.5 (µg/m³)")
        axis.legend(ncol=3, fontsize=8)
        figure.autofmt_xdate()
        return self._save(figure, filename)

    def comparison_bars(self, comparison, metric, filename, title):
        figure, axis = pyplot.subplots(figsize=(8, 4.5))
        axis.bar(comparison["method"], comparison[metric], color="#277da1")
        axis.set(title=title, ylabel=metric.replace("_", " ").title(), ylim=(0, 1))
        axis.tick_params(axis="x", rotation=25)
        return self._save(figure, filename)

    def ablation(self, table):
        figure, axis = pyplot.subplots(figsize=(9, 5))
        positions = numpy.arange(len(table))
        for metric, color in [("precision", "#277da1"), ("recall", "#43aa8b"), ("f1", "#f8961e")]:
            axis.plot(positions, table[metric], marker="o", label=metric.upper(), color=color)
        axis.set_xticks(positions, table["ablation"], rotation=25, ha="right")
        axis.set(title="Ablation study on validation synthetic faults", ylabel="Score", ylim=(0, 1))
        axis.legend()
        return self._save(figure, "ablation_study.png")

    def _save(self, figure, filename):
        figure.tight_layout()
        path = FIGURE_DIR / filename
        figure.savefig(path, dpi=220, bbox_inches="tight")
        pyplot.close(figure)
        return path

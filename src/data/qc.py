"""Write report figures and their underlying data without reading test betas."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from .feature_ranking import FEATURE_SETS
from .splits import SPLITS
from .storage import read_json, temporary_target

COLORS = ["#21606F", "#D58A26", "#735AA6"]
LABELS = ["Training", "Validation", "Held-out test"]
PLOTS = ("subject_counts", "age_distribution", "age_boxplot", "sex_distribution",
         "cpg_missingness", "cpg_variance", "variance_rank", "feature_sizes",
         "methylation_heatmap", "masking_rates", "pca_explained_variance")


def report_paths(has_sex):
    plots = PLOTS if has_sex else tuple(name for name in PLOTS if name != "sex_distribution")
    return ["qc/split_balance.csv", *[f"qc/{name}.{suffix}"
                                     for name in plots for suffix in ("csv", "png", "pdf")]]


def save_plot(root, name, data, fig):
    for suffix in ("csv", "png", "pdf"):
        with temporary_target(root / "qc" / f"{name}.{suffix}") as pending:
            if suffix == "csv":
                data.to_csv(pending, index=False)
            else:
                metadata = {"CreationDate": None, "ModDate": None} if suffix == "pdf" else None
                fig.savefig(pending, dpi=300, bbox_inches="tight", metadata=metadata)
    plt.close(fig)


def axis(title, x, y):
    fig, ax = plt.subplots(figsize=(7.4, 4.3), layout="constrained")
    ax.set(title=title, xlabel=x, ylabel=y)
    ax.spines[["top", "right"]].set_visible(False)
    return fig, ax


def split_figures(dataset, has_sex):
    root = dataset.root
    parts = {split: dataset.load_metadata(split) for split in SPLITS}
    subjects = pd.concat(parts.values(), ignore_index=True)
    age_data = subjects[["sample_id", "split", "age", "sex"]]
    counts = pd.DataFrame({"split": SPLITS, "subjects": [len(part) for part in parts.values()]})
    balance = (subjects.groupby(["split", "sex"], sort=False)["age"]
               .agg(subjects="size", mean_age="mean", sd_age="std", median_age="median",
                    min_age="min", max_age="max").reset_index())
    with temporary_target(root / "qc" / "split_balance.csv") as pending:
        balance.to_csv(pending, index=False)

    fig, ax = axis("Subject counts by partition", "Frozen partition", "Subjects")
    bars = ax.bar(LABELS, counts["subjects"], color=COLORS)
    ax.bar_label(bars, padding=3)
    ax.margins(y=0.16)
    save_plot(root, "subject_counts", counts, fig)

    fig, ax = axis("Chronological age distributions", "Chronological age (years)", "Subjects (%)")
    bins = np.histogram_bin_edges(subjects["age"], bins="auto")
    density = []
    for (split, part), label, color in zip(parts.items(), LABELS, COLORS, strict=True):
        count, _ = np.histogram(part["age"], bins=bins)
        percent = 100 * count / len(part)
        ax.stairs(percent, bins, label=label, color=color, linewidth=1.8)
        density.append(pd.DataFrame({"split": split, "age_bin_left": bins[:-1],
                                     "age_bin_right": bins[1:], "count": count, "percent": percent}))
    ax.legend(frameon=False)
    save_plot(root, "age_distribution", pd.concat(density, ignore_index=True), fig)

    fig, ax = axis("Chronological age balance", "Frozen partition", "Chronological age (years)")
    boxes = ax.boxplot([part["age"] for part in parts.values()], patch_artist=True)
    for patch, color in zip(boxes["boxes"], COLORS, strict=True):
        patch.set_facecolor(color)
        patch.set_alpha(0.55)
    ax.set_xticks(range(1, len(LABELS) + 1), LABELS)
    save_plot(root, "age_boxplot", age_data, fig)

    if has_sex:
        sex = pd.crosstab(subjects["split"], subjects["sex"]).reindex(SPLITS)
        percents = sex.div(sex.sum(axis=1), axis=0) * 100
        fig, ax = axis("Recorded sex by partition", "Frozen partition", "Subjects (%)")
        bottom = np.zeros(len(sex))
        palette = matplotlib.colormaps["Set2"].colors
        for i, label in enumerate(sex.columns):
            ax.bar(LABELS, percents[label], bottom=bottom, label=label.title(), color=palette[i])
            bottom += percents[label].to_numpy()
        ax.legend(frameon=False, ncols=2)
        records = sex.reset_index().melt(id_vars="split", value_name="subjects")
        records["percent"] = percents.to_numpy().ravel(order="F")
        save_plot(root, "sex_distribution", records, fig)


def feature_figures(root):
    summary = pd.read_csv(root / "qc" / "training_probe_qc.csv")
    summary = summary.loc[summary["is_cpg"]]
    ranking = pd.read_csv(root / "features" / "training_ranking.csv")
    definitions = read_json(root / "features" / "definitions.json")
    for name, field, title, label in [
        ("cpg_missingness", "train_missing_fraction", "Natural CpG missingness in training",
         "Fraction of training subjects missing"),
        ("cpg_variance", "train_variance", "CpG beta variance in training", "Sample variance (beta²)"),
    ]:
        values = summary[field].dropna()
        bins = np.linspace(0, 1, num=41) if field == "train_missing_fraction" else 40
        counts, edges = np.histogram(values, bins=bins)
        fig, ax = axis(title, label, "CpG count (symmetric log scale)")
        ax.stairs(counts, edges, fill=True, color=COLORS[0], alpha=0.8)
        ax.set_yscale("symlog", linthresh=1)
        save_plot(root, name, pd.DataFrame({"left_edge": edges[:-1], "right_edge": edges[1:],
                                           "cpg_count": counts}), fig)
    fig, ax = axis("Training variance by CpG rank", "CpG rank (highest variance first)",
                   "Training sample variance (beta²)")
    ax.plot(ranking["rank"], ranking["train_variance"], color=COLORS[0], linewidth=1.7,
            rasterized=True)
    ax.set_yscale("log")
    save_plot(root, "variance_rank", ranking[["rank", "cpg_id", "train_variance"]], fig)

    sizes = pd.DataFrame({"feature_set": FEATURE_SETS,
                          "cpgs": [definitions["sizes"][name] for name in FEATURE_SETS]})
    fig, ax = axis("Nested feature context sizes", "Feature context", "Eligible CpGs")
    bars = ax.bar(sizes["feature_set"], sizes["cpgs"], color=COLORS[0])
    ax.bar_label(bars, labels=[f"{size:,}" for size in sizes["cpgs"]], padding=3)
    ax.margins(y=0.16)
    save_plot(root, "feature_sizes", sizes, fig)


def heatmap_and_pca(dataset, seed):
    top = dataset.load_methylation("train", "top10k")
    shown = min(60, len(top.cpg_ids))
    rng = np.random.default_rng(seed)
    selection = np.sort(rng.choice(len(top.sample_ids), size=min(48, len(top.sample_ids)), replace=False))
    heat = top.values[selection, :shown]
    fig, ax = axis("Representative training methylation profiles",
                   "Top-ranked CpGs in rank order", "Sampled training subjects")
    palette = matplotlib.colormaps["viridis"].with_extremes(bad="#dddddd")
    view = ax.imshow(heat, aspect="auto", vmin=0, vmax=1, cmap=palette, interpolation="nearest")
    fig.colorbar(view, ax=ax, label="Methylation beta")
    if np.isnan(heat).any():
        ax.legend(handles=[Patch(facecolor="#dddddd", label="Naturally missing")],
                  loc="upper right", framealpha=0.95)
    ax.set_xticks([])
    ax.set_yticks([])
    heat_table = pd.DataFrame(heat, columns=top.cpg_ids[:shown])
    heat_table.insert(0, "sample_id", [top.sample_ids[i] for i in selection])
    save_plot(dataset.root, "methylation_heatmap", heat_table, fig)

    values = top.values.astype(np.float64)
    values -= np.nanmean(values, axis=0)
    values[np.isnan(values)] = 0  # Centered training mean fill.
    spectrum = np.linalg.eigvalsh(values @ values.T)[::-1]
    components = np.maximum(spectrum[:min(values.shape[0] - 1, values.shape[1])], 0)
    explained = components / components.sum()
    pca = pd.DataFrame({"component": np.arange(1, len(explained) + 1),
                        "explained_variance_fraction": explained,
                        "cumulative_fraction": np.cumsum(explained)})
    fig, ax = axis(f"Training-only PCA at {len(top.cpg_ids):,} CpGs", "Principal components",
                   "Cumulative explained variance (%)")
    ax.plot(pca["component"], 100 * pca["cumulative_fraction"], color=COLORS[0], linewidth=1.8)
    ax.set_ylim(0, 102)
    save_plot(dataset.root, "pca_explained_variance", pca, fig)


def masking_figure(root, manifests):
    table = pd.DataFrame(manifests)[["split", "target_panel", "seed", "missingness",
                                     "observed_count", "masked_count", "realized_missingness"]]
    fig, ax = axis("Validation masking-rate verification", "Requested rate (% of observed cells)",
                   "Realized rate (% of observed cells)")
    maximum = 100 * table["missingness"].max() + 5
    ax.plot([0, maximum], [0, maximum], color="#61656B", linestyle="--", label="Exact match")
    for (panel, rows), marker, color in zip(table.groupby("target_panel"),
                                            ("o", "x"), COLORS[:2], strict=True):
        ax.scatter(100 * rows["missingness"], 100 * rows["realized_missingness"],
                   marker=marker, color=color, label=panel, s=42)
    ax.legend(frameon=False)
    save_plot(root, "masking_rates", table, fig)


def make_reports(dataset, has_sex, manifests, seed):
    split_figures(dataset, has_sex)
    feature_figures(dataset.root)
    heatmap_and_pca(dataset, seed)
    masking_figure(dataset.root, manifests)
    return {"figures": [name for name in PLOTS if has_sex or name != "sex_distribution"],
            "test_methylation_used": False}

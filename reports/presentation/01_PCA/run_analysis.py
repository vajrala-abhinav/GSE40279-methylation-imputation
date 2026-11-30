"""Reproduce the training-only PCA presentation tables and figures."""

import argparse
from importlib.metadata import version
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.stats import pearsonr, spearmanr
from threadpoolctl import threadpool_limits

from src.data.controls import permute_columns, verify_marginals
from src.data.feature_ranking import FEATURE_SETS
from src.data.loaders import Dataset
from src.data.storage import file_record, read_json, write_json

CONTEXTS = dict(zip(FEATURE_SETS, ("10k", "75k", "50% eligible", "Full eligible"), strict=True))
COLORS = ("#007A78", "#4561AE", "#9B4F96", "#B65E19")
CONDITIONS = ("Original", "Shuffled")
THRESHOLDS = (50, 75, 90, 95)
CHECKPOINTS = (10, 20, 50, 100)
BLOCK = 8192


def centered_gram(values):
    """Accumulate the beta-scale subject Gram, as in dataset QC PCA, in feature blocks."""
    centered = values.astype(np.float64)
    means = np.nanmean(centered, axis=0)
    if not np.isfinite(means).all():
        raise ValueError("At least one CpG lacks a finite training mean")
    centered -= means
    centered[np.isnan(centered)] = 0  # Training mean fill on the original scale.
    return centered @ centered.T


def spectrum(gram, n_features):
    n = len(gram)
    values, vectors = eigh(gram / (n - 1))
    rank = min(n - 1, n_features)
    values = values[::-1][:rank]
    if values[-1] < -1e-10 * values[0] or values[0] <= 0:
        raise ValueError("Subject-space Gram does not have the expected positive spectrum")
    values = np.maximum(values, 0)
    np.testing.assert_allclose(values.sum(), np.trace(gram) / (n - 1), rtol=1e-12)
    scores = vectors[:, ::-1][:, :rank] * np.sqrt(values * (n - 1))
    anchor = np.argmax(np.abs(scores), axis=0)
    scores *= np.where(scores[anchor, np.arange(rank)] < 0, -1, 1)
    return values, scores


def frozen_inputs(dataset):
    source = dataset.root
    manifest_path = source / "dataset_manifest.json"
    manifest = read_json(manifest_path)
    if manifest["accession"] != "GSE40279" or manifest["provenance"] != "geo_download":
        raise ValueError("Expected the frozen official GSE40279 data")
    required = ["metadata/splits.csv", "processed/sample_ids.txt", "processed/probe_ids.txt",
                "features/definitions.json", "features/training_ranking.csv", "controls/generator.json",
                *[f"features/{name}.txt" for name in CONTEXTS]]
    checked = {}
    for name in required:
        record = file_record(source / name)
        if record != manifest["artifacts"][name]:
            raise ValueError(f"Frozen input differs from its manifest: {name}")
        checked[name] = record
    metadata = dataset.load_metadata("train")
    if len(metadata) != 459 or metadata["subject_id"].duplicated().any():
        raise ValueError("Expected exactly 459 distinct training subjects")
    if not np.isfinite(metadata["age"]).all():
        raise ValueError("Training age metadata is missing or invalid")
    features = {name: dataset.load_feature_ids(name) for name in CONTEXTS}
    ranking = tuple(pd.read_csv(source / "features/training_ranking.csv")["cpg_id"])
    sizes = [len(ids) for ids in features.values()]
    if (features["full"] != ranking or sizes != sorted(set(sizes))
            or any(ranking[:len(ids)] != ids for ids in features.values())):
        raise ValueError("Feature contexts do not match the frozen nested training ranking")
    seed = read_json(source / "controls/generator.json")["seeds"]["train"]
    return metadata, features, seed, {
        "accession": manifest["accession"], "dataset_manifest": file_record(manifest_path),
        "frozen_inputs": checked, "training_subjects": len(metadata),
        "split": "train", "shuffle_seed": seed,
        "block_cpgs": BLOCK, "validation_or_test_profiles_used": False,
    }


def analyze(dataset, metadata, features, shuffle_seed):
    grams = {name: np.zeros((len(metadata), len(metadata)), dtype=np.float64) for name in CONDITIONS}
    tables, summaries, score_tables, correlations = [], [], [], []
    expected_ids = tuple(metadata["sample_id"])
    done, missing = 0, 0
    for context, cpg_ids in features.items():
        for start in range(done, len(cpg_ids), BLOCK):
            block = dataset.load_columns("train", cpg_ids[start:start + BLOCK])
            if block.sample_ids != expected_ids:
                raise ValueError("Training methylation rows and metadata do not align")
            surrogate = permute_columns(block, "train", shuffle_seed)
            verify_marginals(block, surrogate)
            missing += int(np.isnan(block.values).sum())
            for name, matrix in zip(CONDITIONS, (block, surrogate), strict=True):
                grams[name] += centered_gram(matrix.values)
        done = len(cpg_ids)
        np.testing.assert_allclose(np.trace(grams["Original"]), np.trace(grams["Shuffled"]), rtol=1e-12)
        for name, gram in grams.items():
            eigenvalues, scores = spectrum(gram, done)
            ratios = eigenvalues / eigenvalues.sum()
            cumulative = np.cumsum(ratios)
            cumulative[-1] = 1
            table = pd.DataFrame({
                "context": context, "cpg_count": done, "condition": name,
                "component": np.arange(1, len(ratios) + 1), "eigenvalue_beta_squared": eigenvalues,
                "explained_variance_fraction": ratios, "cumulative_fraction": cumulative,
            })
            tables.append(table)
            thresholds = {f"pcs_to_{p}pct": int(np.searchsorted(cumulative, p / 100) + 1) for p in THRESHOLDS}
            checkpoints = {f"cumulative_pct_pc{k}": 100 * cumulative[k - 1] for k in CHECKPOINTS}
            summaries.append({
                "context": context, "cpg_count": done, "condition": name,
                "pcs_available": len(ratios), "training_missing_cells": missing,
                "total_variance_beta_squared": eigenvalues.sum(), "pc1_explained_pct": 100 * ratios[0],
                **thresholds, **checkpoints,
            })

            if name == "Original" and context in ("top10k", "top75k"):
                pc_names = [f"PC{k}" for k in range(1, 11)]
                joined = pd.concat([metadata[["sample_id", "age", "sex"]].reset_index(drop=True),
                                    pd.DataFrame(scores[:, :10], columns=pc_names)], axis=1)
                score_tables.append(joined.assign(context=context, cpg_count=done))
                for pc in pc_names:
                    correlations.append({
                        "context": context, "cpg_count": done, "pc": pc, "n": len(metadata),
                        "pearson_r": pearsonr(joined["age"], joined[pc]).statistic,
                        "spearman_rho": spearmanr(joined["age"], joined[pc]).statistic,
                    })
        print(f"{CONTEXTS[context]} ({done:,} CpGs): original and shuffled spectra complete", flush=True)

    return {
        "explained_variance": pd.concat(tables, ignore_index=True),
        "variance_summary": pd.DataFrame(summaries),
        "pc_scores": pd.concat(score_tables, ignore_index=True),
        "age_pc_correlations": pd.DataFrame(correlations),
    }


def style(ax, title, x_label, y_label):
    ax.set(title=title, xlabel=x_label, ylabel=y_label)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.19)
    ax.set_axisbelow(True)


def save(fig, directory, stem):
    for suffix in ("png", "pdf"):
        fig.savefig(directory / f"{stem}.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def figure_spectra(tables, out):
    values = tables["explained_variance"]
    original = values[values["condition"] == "Original"]
    fig, ax = plt.subplots(1, 2, figsize=(11.6, 4.3), layout="constrained")
    cumulative, cum_ax = plt.subplots(figsize=(9.3, 5.2), layout="constrained")
    for (context, label), color in zip(CONTEXTS.items(), COLORS, strict=True):
        part = original[original["context"] == context]
        start = part.iloc[:30]
        ax[0].plot(start["component"], start["explained_variance_fraction"], color=color, lw=2)
        ax[1].plot(part["component"], part["explained_variance_fraction"], color=color, lw=2, label=label)
        cum_ax.plot(part["component"], part["cumulative_fraction"], color=color, lw=2.2, label=label)
    style(ax[0], "First 30 PCs", "Principal component", "Variance per component")
    style(ax[1], "Full spectrum", "Principal component", "Variance per component (log scale)")
    ax[1].set_yscale("log")
    for panel in ax:
        panel.yaxis.set_major_formatter(PercentFormatter(1, decimals=None))
    ax[1].legend(frameon=False)
    fig.suptitle("Methylation variance declines gradually after the leading PCs", fontsize=15, weight="bold")
    save(fig, out, "01_scree")
    for target in (0.5, 0.75, 0.9, 0.95):
        cum_ax.axhline(target, color="#687381", alpha=0.3, lw=0.8, ls="--")
    style(cum_ax, "Cumulative explained variance by CpG context", "Number of principal components",
          "Cumulative variance explained")
    cum_ax.yaxis.set_major_formatter(PercentFormatter(1))
    cum_ax.set(xlim=(0, len(part)), ylim=(0, 1.02))
    cum_ax.legend(frameon=False, loc="lower right")
    save(cumulative, out, "02_cumulative_by_context")

    fig, panels = plt.subplots(2, 2, figsize=(10.7, 6.9), sharex=True, sharey=True, layout="constrained")
    for ax, (context, label) in zip(panels.flat, CONTEXTS.items(), strict=True):
        for name, linestyle, color in zip(CONDITIONS, ("-", "--"), ("#007A78", "#BD5B29"), strict=True):
            part = values[(values["context"] == context) & (values["condition"] == name)]
            ax.plot(part["component"], part["cumulative_fraction"], lw=2.3, ls=linestyle,
                    color=color, label=name)
        style(ax, label, "", "")
        ax.set_xscale("log")
        ax.set_xticks([1, 10, 50, 100, 458], ["1", "10", "50", "100", "458"])
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set(ylim=(0, 1.02), xlim=(1, 458))
    panels[0, 0].legend(frameon=False, loc="upper left")
    fig.supxlabel("Number of principal components (log scale)")
    fig.supylabel("Cumulative variance explained")
    fig.suptitle("Shuffling CpGs flattens the leading variance spectrum", fontsize=15, weight="bold")
    save(fig, out, "05_original_vs_shuffled")


def figure_scores(tables, out):
    faces = tables["pc_scores"]
    variance = tables["explained_variance"]
    for color_by, stem in (("age", "03_scores_by_age"), ("sex", "04_scores_by_sex")):
        fig, panels = plt.subplots(1, 2, figsize=(11.8, 4.5), layout="constrained")
        for panel, context in zip(panels, ("top10k", "top75k"), strict=True):
            subjects = faces[faces["context"] == context]
            explained = variance[(variance["context"] == context) & (variance["condition"] == "Original")]
            pc1, pc2 = 100 * explained["explained_variance_fraction"].iloc[:2]
            style(panel, f"{CONTEXTS[context]} CpGs", f"PC1 score ({pc1:.1f}% of variance)",
                  f"PC2 score ({pc2:.1f}% of variance)")
            if color_by == "age":
                age = panel.scatter(subjects["PC1"], subjects["PC2"], c=subjects["age"], cmap="viridis",
                                    vmin=faces["age"].min(), vmax=faces["age"].max(), s=22, alpha=0.85,
                                    linewidths=0)
            else:
                palette = {"female": "#6F55A2", "male": "#007A78", "unknown": "#676B72"}
                for level, group in subjects.groupby("sex", sort=True):
                    panel.scatter(group["PC1"], group["PC2"], color=palette.get(level, "#676B72"),
                                  s=18, alpha=0.67, linewidths=0, label=f"{level.title()} (n={len(group)})")
                panel.legend(frameon=False)
        if color_by == "age":
            fig.colorbar(age, ax=panels, label="Chronological age (years)", shrink=0.83)
        fig.suptitle(f"Training methylation profiles colored by {color_by}", fontsize=15, weight="bold")
        save(fig, out, stem)

    data = tables["age_pc_correlations"]
    matrix = []
    labels = []
    for context in ("top10k", "top75k"):
        subset = data[data["context"] == context]
        for name, title in (("pearson_r", "Pearson r"), ("spearman_rho", "Spearman ρ")):
            matrix.append(subset[name].to_numpy())
            labels.append(f"{CONTEXTS[context]} · {title}")
    matrix = np.stack(matrix)
    fig, ax = plt.subplots(figsize=(11, 3.8), layout="constrained")
    plot = ax.imshow(matrix, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(np.arange(10), [f"PC{k}" for k in range(1, 11)])
    ax.set_yticks(np.arange(len(labels)), labels)
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            ax.text(j, i, f"{value:+.2f}", ha="center", va="center",
                    color="white" if abs(value) >= 0.64 else "#162330", fontsize=10)
    ax.axhline(1.5, color="white", lw=2)
    ax.set_title("Exploratory age associations with the first 10 PCs", loc="left", weight="bold")
    fig.colorbar(plot, ax=ax, label="Correlation", shrink=0.85)
    save(fig, out, "06_age_pc_correlations")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.labelcolor": "#253443", "axes.titlecolor": "#152330"})
    with Dataset(args.data_root) as dataset, threadpool_limits(limits=args.threads):
        metadata, features, seed, provenance = frozen_inputs(dataset)
        tables = analyze(dataset, metadata, features, seed)
    for folder in ("figures", "tables"):
        (args.output / folder).mkdir(exist_ok=True, parents=True)
    for name, frame in tables.items():
        frame.to_csv(args.output / "tables" / f"{name}.csv", index=False)
    figure_spectra(tables, args.output / "figures")
    figure_scores(tables, args.output / "figures")
    provenance.update({
        "pca": "float64 covariance on centered beta values; cumulative subject Gram; full eigenspectrum",
        "pca_sign_rule": "largest-magnitude training score is oriented positive",
        "packages": {name: version(name) for name in ("numpy", "scipy", "pandas", "matplotlib")},
        "tables": {p.name: file_record(p) for p in sorted((args.output / "tables").glob("*.csv"))},
    })
    write_json(args.output / "analysis_manifest.json", provenance)
    print(f"Saved PCA figures and tables under {args.output}", flush=True)


if __name__ == "__main__":
    main()

"""Freeze, then score the one-shot GSE40279 held-out protocol."""

import argparse
import hashlib
from itertools import combinations
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

from src.dae.model import DenoisingAutoencoder, predict as predict_dae, training_means
from src.data.loaders import Dataset
from src.data.storage import data_root, file_record, pipeline_lock, read_json, write_json
from src.evaluation.bootstrap import paired_rmse
from src.evaluation.metrics import masked_metrics, relative_rmse, summary
from src.experiments.design import MaskCase, save_npz
from src.experiments.fit import FittedContext, Query

CPU = ROOT / "reports" / "cpu" / "80d4417bbd18d71f"
DAE = ROOT / "reports" / "dae" / "dae-853afd4f663aa82d"
REPORT = ROOT / "reports" / "presentation" / "07_Supplementary" / "final_test"
METHODS = ("mean", "knn", "svd", "regression", "dae")
LABELS = dict(zip(METHODS, ("Training mean", "PCA-KNN", "Inductive SVD", "PC ridge", "DAE"), strict=True))
COLORS = dict(zip(METHODS, ("#626A73", "#1766A5", "#188052", "#BB550C", "#7645A5"), strict=True))
CONTEXTS = {"optimized": "top10k", "controlled75k": "top75k"}
FEATURE_COUNTS = {"top10k": 10_000, "top75k": 75_000}
MASK_SEEDS = (50279, 50280, 50281, 50282, 50283)
MISSINGNESS = 0.2
BOOTSTRAP = {"seed": 123415, "repetitions": 1000}
N_TRAIN, N_TEST, N_TARGET = 459, 98, 10_000
MASKED_PER_SEED = 196_000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def ids_digest(ids):
    return hashlib.sha256("".join(f"{value}\n" for value in ids).encode("utf-8")).hexdigest()


def inputs(dataset):
    manifest_path = dataset.root / "dataset_manifest.json"
    manifest = read_json(manifest_path)
    require(manifest == read_json(CPU / "dataset_input_manifest.json"),
            "Dataset differs from the CPU run input")
    dae_manifest = read_json(DAE / "dataset_manifest.json")
    dae_run = read_json(DAE / "run_manifest.json")
    require(file_record(manifest_path) == dae_manifest["source_manifest"],
            "Dataset differs from the DAE export source")
    require(file_record(DAE / "dataset_manifest.json")["sha256"] == dae_run["data"],
            "DAE run does not recognize the archived export manifest")
    index_files = (
        "metadata/splits.csv", "processed/sample_ids.txt", "processed/probe_ids.txt",
        "features/top10k.txt", "features/top75k.txt",
    )
    for name in index_files:
        require(file_record(dataset.root / name) == manifest["artifacts"][name],
                f"Frozen inputs changed: {name}")

    subjects = {split: dataset.load_metadata(split) for split in ("train", "test")}
    pairs = [(frame["sample_id"], frame["subject_id"]) for frame in subjects.values()]
    for (samples, people), count in zip(pairs, (N_TRAIN, N_TEST), strict=True):
        require(len(samples) == count and samples.is_unique and people.is_unique,
                "Unexpected subject count or duplicate subject identity")
    require(all(set(pairs[0][i]).isdisjoint(pairs[1][i]) for i in (0, 1)),
            "Training and test subjects overlap")

    cpgs = {context: dataset.load_feature_ids(context) for context in FEATURE_COUNTS}
    require(all(len(cpgs[context]) == count for context, count in FEATURE_COUNTS.items())
            and cpgs["top75k"][:N_TARGET] == cpgs["top10k"], "Unexpected nested target axes")
    archive_ids = dataset.root / "colab_dae" / "top75k_cpg_ids.txt"
    require(file_record(archive_ids) == dae_manifest["files"]["top75k_cpg_ids.txt"]
            and tuple(archive_ids.read_text(encoding="utf-8").splitlines()) == cpgs["top75k"],
            "DAE ordered features differ from the frozen context")
    archive_samples = dataset.root / "colab_dae" / "train_sample_ids.txt"
    require(file_record(archive_samples) == dae_manifest["files"]["train_sample_ids.txt"]
            and tuple(archive_samples.read_text(encoding="utf-8").splitlines()) == tuple(subjects["train"]["sample_id"]),
            "DAE training IDs differ from the frozen training split")
    cpu_settings = read_json(CPU / "selected_configurations.json")
    dae_settings = read_json(DAE / "selected_model_config.json")
    configs = {role: {method: (dae_settings[role] if method == "dae" else cpu_settings[method][role])
                      for method in METHODS} for role in CONTEXTS}
    for role, settings in configs.items():
        require(all(config["context"] == CONTEXTS[role] for config in settings.values()),
                f"Archived context mismatch for {role}")
    for name in ("src/dae/model.py", "src/evaluation/metrics.py", "src/evaluation/bootstrap.py",
                 "src/experiments/design.py"):
        require(file_record(ROOT / name)["sha256"] == dae_run["code"][name],
                f"Code differs from the archived DAE run: {name}")
    return manifest, subjects, cpgs, configs, dae_run


def read_checkpoints(dataset, directory, cpgs, configs, dae_run):
    history = pd.read_csv(DAE / "training_history.csv")
    models, evidence = {}, {}
    for role, context in CONTEXTS.items():
        model_file = directory / context / "model.pt"
        fit_file = directory / context / "fit.json"
        status = read_json(fit_file)
        record = file_record(model_file)
        require(record == status["checkpoint"], f"Checkpoint hash or size mismatch: {context}")
        params = configs[role]["dae"]["params"]
        epochs = configs[role]["dae"]["refit_epochs"]
        raw = torch.load(model_file, map_location="cpu", weights_only=True)
        require(raw["architecture"] == params and raw["target_count"] == N_TARGET
                and raw["seed"] == dae_run["config"]["seed"]
                and tuple(raw["cpg_ids"]) == cpgs[context],
                f"DAE checkpoint parameters, seed or ordered CpGs differ: {context}")
        require(status["epochs"] == status["selected_epoch"] == epochs and status["best_inner_rmse"] is None
                and len(status["history"]) == epochs, f"Unexpected final refit epoch history: {context}")
        final = history[(history["context"] == context) & (history["condition"] == "normal")
                        & (history["phase"] == "final") & (history["role"] == role)].sort_values("epoch")
        require(len(final) == epochs and final["inner_stop_rmse"].isna().all()
                and set(final["architecture"]) == {params["name"]}
                and set(final["selected_epoch"]) == {epochs},
                f"Archived normal-data history does not identify this refit: {context}")
        for entry, archived in zip(status["history"], final.itertuples(), strict=True):
            require(entry["epoch"] == archived.epoch and entry["inner_stop_rmse"] is None
                    and np.isclose(entry["train_mse"], archived.train_mse, rtol=1e-13, atol=0),
                    f"Training history differs from the archived normal fit: {context}")

        train = dataset.load_methylation("train", context)
        require(train.cpg_ids == cpgs[context] and len(train.sample_ids) == N_TRAIN,
                "Checkpoint verification used an unexpected training matrix")
        means = training_means(train.values)
        state = raw["model"]
        require(all(isinstance(value, torch.Tensor) and bool(torch.isfinite(value).all())
                    for value in state.values()), f"Invalid DAE tensors: {context}")
        np.testing.assert_array_equal(state["means"].numpy(), means)
        model = DenoisingAutoencoder(len(cpgs[context]), params, means)
        model.load_state_dict(state, strict=True)
        model.eval()
        models[role] = model
        evidence[context] = {
            "checkpoint": record, "fit_json": file_record(fit_file),
            "epochs": epochs, "seed": raw["seed"], "architecture": params,
            "ordered_cpg_ids_sha256": ids_digest(cpgs[context]),
            "archived_epoch_history_matches": True, "frozen_training_means_match": True,
        }
        print(f"Verified {context} checkpoint, ordered CpGs, and archived normal-fit history", flush=True)
    return models, evidence


def define_protocol(dataset, manifest, subjects, cpgs, configs, dae_run, checkpoints):
    code = ("scripts/run_final_eval.py", "src/experiments/fit.py", "src/experiments/design.py",
            "src/methods/baseline.py", "src/methods/knn.py", "src/methods/svd.py",
            "src/methods/regression.py", "src/dae/model.py", "src/evaluation/metrics.py",
            "src/evaluation/bootstrap.py")
    return {
        "evaluation": "Held-out test", "accession": manifest["accession"],
        "train_subjects": N_TRAIN, "test_subjects": N_TEST,
        "subject_axes_sha256": {split: ids_digest(frame["sample_id"]) for split, frame in subjects.items()},
        "split_file": file_record(dataset.root / "metadata" / "splits.csv"),
        "dataset_manifest": file_record(dataset.root / "dataset_manifest.json"),
        "target_panel": "target10k", "target_count": N_TARGET, "target_ids_sha256": ids_digest(cpgs["top10k"]),
        "feature_counts": FEATURE_COUNTS, "feature_axes_sha256": {k: ids_digest(v) for k, v in cpgs.items()},
        "mask_rate": MISSINGNESS, "mask_seeds": list(MASK_SEEDS), "masked_cells_per_seed": MASKED_PER_SEED,
        "mask_algorithm": "MaskCase.create; PCG64 draws without replacement from observed target cells, sorted row-major",
        "pooling": "Pooled over all five seeds; paired subject bootstrap keeps each subject's masks together",
        "bootstrap": BOOTSTRAP | {"interval": "two-sided percentile 95%"},
        "prediction_clip": [0, 1], "inference_device": "CPU",
        "cpu_run": CPU.name, "dae_run": DAE.name, "dae_signature": dae_run["signature"],
        "selected_settings": configs, "checkpoint_verification": checkpoints,
        "code": {name: file_record(ROOT / name) for name in code},
        "versions": {"numpy": np.__version__, "torch": str(torch.__version__)},
    }


def fit_cpu(dataset, cpgs, configs):
    fitted = {}
    for role, context in CONTEXTS.items():
        train = dataset.load_methylation("train", context)
        require(train.cpg_ids == cpgs[context] and len(train.sample_ids) == N_TRAIN, "Unexpected CPU fitting data")
        cfg = configs[role]
        context_fit = FittedContext(train.values, N_TARGET, [(m, cfg[m]["params"]) for m in METHODS[:-1]])
        _ = context_fit.basis
        _ = context_fit.reference_targets
        context_fit.regression(**cfg["regression"]["params"])
        fitted[role] = context_fit
        print(f"Refit frozen CPU settings for {role} on {len(train.sample_ids)} training subjects", flush=True)
    return fitted


def score_test(dataset, private, subjects, cpgs, configs, cpu_models, dae_models):
    expected = tuple(subjects["test"]["sample_id"])
    test = dataset.load_methylation("test", "top75k", allow_test=True)
    require(test.sample_ids == expected and test.cpg_ids == cpgs["top75k"], "Unexpected held-out matrix axes")
    pairs = [(role, method) for role in CONTEXTS for method in METHODS]
    subject = {pair: np.zeros((N_TEST, 4)) for pair in pairs}
    feature = {pair: np.zeros((N_TARGET, 6)) for pair in pairs}
    rows, mask_records = [], []
    for seed in MASK_SEEDS:
        case = MaskCase.create(expected, cpgs["top10k"], test.values[:, :N_TARGET], seed, MISSINGNESS)
        require(len(case.truth) == MASKED_PER_SEED, "Mask does not have the frozen size")
        saved = private / f"mask-{seed}.npz"
        save_npz(saved, row=case.row, col=case.col, truth=case.truth,
                 sample_ids=np.asarray(case.sample_ids), cpg_ids=np.asarray(case.cpg_ids))
        mask_records.append({"seed": seed, "cells": len(case.truth), "artifact": file_record(saved)})
        masked = case.mask(test.values, test.sample_ids, test.cpg_ids[:N_TARGET])
        require(np.isnan(masked[case.row, case.col]).all()
                and np.array_equal(masked[:, N_TARGET:], test.values[:, N_TARGET:], equal_nan=True),
                "Mask did not isolate the shared targets")
        for role, context in CONTEXTS.items():
            visible = masked[:, :FEATURE_COUNTS[context]]
            query = Query(cpu_models[role], visible)
            for method in METHODS:
                if method == "dae":
                    prediction = predict_dae(dae_models[role], visible, case, 24, torch.device("cpu"))
                else:
                    prediction = query.predict(method, configs[role][method]["params"])[case.row, case.col]
                    prediction = np.clip(prediction, 0, 1).astype(np.float32, copy=False)
                subj, feats = masked_metrics(case.truth, prediction, case.row, case.col, N_TEST, N_TARGET)
                subject[role, method] += subj
                feature[role, method] += feats
                rows.append({"evaluation": "Held-out test", "role": role, "context": context,
                             "target_panel": "target10k", "method": method, "seed": seed,
                             **summary(subj, feats)})
                save_npz(private / f"pred-{role}-{method}-{seed}.npz", prediction=prediction)
        print(f"Scored all ten model/context pairs on mask seed {seed}", flush=True)

    totals, differences = [], []
    for role, context in CONTEXTS.items():
        base = summary(subject[role, "mean"], feature[role, "mean"])["rmse"]
        for method in METHODS:
            values = summary(subject[role, method], feature[role, method])
            require(values["masked_cells"] == MASKED_PER_SEED * len(MASK_SEEDS), "Unexpected pooled count")
            lo, hi, _ = paired_rmse(subject[role, method], subject[role, "mean"], **BOOTSTRAP)
            totals.append({"evaluation": "Held-out test", "role": role, "context": context,
                           "feature_count": FEATURE_COUNTS[context], "method": method, "target_panel": "target10k",
                           "subjects": N_TEST, "seeds": len(MASK_SEEDS), "rate": MISSINGNESS, **values,
                           "baseline_rmse": base, "improvement_pct": relative_rmse(values["rmse"], base),
                           "rmse_delta_vs_mean_lower": lo, "rmse_delta_vs_mean_upper": hi})
            save_npz(private / f"stats-{role}-{method}.npz", subject=subject[role, method],
                     feature=feature[role, method], sample_ids=np.asarray(expected), cpg_ids=np.asarray(cpgs["top10k"]))
        for first, second in combinations(METHODS, 2):
            a, b = subject[role, first], subject[role, second]
            lo, hi, _ = paired_rmse(a, b, **BOOTSTRAP)
            point = np.sqrt(a[:, 1].sum()/a[:, 0].sum()) - np.sqrt(b[:, 1].sum()/b[:, 0].sum())
            differences.append({"evaluation": "Held-out test", "role": role, "context": context,
                                "method_a": first, "method_b": second, "rmse_a_minus_b": point,
                                "lower": lo, "upper": hi, "subjects": N_TEST,
                                "bootstrap_draws": BOOTSTRAP["repetitions"]})
    np.testing.assert_array_equal(subject["optimized", "mean"], subject["controlled75k", "mean"])
    return pd.DataFrame(totals), pd.DataFrame(rows), pd.DataFrame(differences), mask_records


def save_plots(output, totals, comparisons):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 12, "axes.titlesize": 14, "axes.titleweight": "bold", "pdf.fonttype": 42})
    labels = {"optimized": "10k optimized", "controlled75k": "75k controlled"}
    for metric, name, ylabel in (("rmse", "final_test_rmse", "Pooled RMSE"),
                                 ("improvement_pct", "final_test_improvement", "RMSE reduction (%)")):
        fig, panels = plt.subplots(1, 2, figsize=(11.8, 4.6), sharey=True, layout="constrained")
        for ax, (role, label) in zip(panels, labels.items(), strict=True):
            values = totals[totals.role == role].set_index("method").loc[list(METHODS), metric]
            bars = ax.bar(range(len(METHODS)), values, color=list(COLORS.values()), width=.64)
            ax.bar_label(bars, [f"{x:.4f}" if metric == "rmse" else f"{x:.2f}%" for x in values], padding=4)
            ax.set_xticks(range(len(METHODS)), ["Mean", "KNN", "SVD", "Ridge", "DAE"])
            ax.set(title=label, ylim=(min(0, totals[metric].min()*1.12), totals[metric].max()*1.17))
            ax.grid(axis="y", alpha=.22)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
        panels[0].set_ylabel(ylabel)
        fig.suptitle("Final held-out test · 98 subjects · five masks at 20%", weight="bold")
        for ext in ("png", "pdf"):
            fig.savefig(output / f"{name}.{ext}", dpi=240, bbox_inches="tight")
        plt.close(fig)

    # Always compare to the frozen SVD reference, regardless of observed ranking.
    reference = "svd"
    others = [m for m in METHODS if m != reference]
    interval_rows = []
    fig, panels = plt.subplots(1, 2, figsize=(11.8, 4.8), sharex=True, sharey=True, layout="constrained")
    for ax, (role, label) in zip(panels, labels.items(), strict=True):
        for i, method in enumerate(others):
            table = comparisons[comparisons.role == role]
            row = table[((table.method_a == method) & (table.method_b == reference))
                        | ((table.method_b == method) & (table.method_a == reference))].iloc[0]
            delta, lo, hi = (row.rmse_a_minus_b, row.lower, row.upper) if row.method_a == method else (
                -row.rmse_a_minus_b, -row.upper, -row.lower)
            interval_rows.append({"role": role, "method": method, "reference": reference,
                                  "rmse_difference": delta, "lower": lo, "upper": hi})
            ax.errorbar(delta, i, xerr=[[max(0, delta-lo)], [max(0, hi-delta)]],
                        fmt="o", color=COLORS[method], capsize=4, markersize=8)
        ax.set_yticks(range(len(others)), [LABELS[m] for m in others])
        ax.axvline(0, color="#717C88", ls="--")
        ax.set(title=label, xlabel="RMSE minus inductive SVD")
        ax.grid(axis="y", alpha=.22)
        ax.spines[["top", "right"]].set_visible(False)
    panels[0].invert_yaxis()
    fig.suptitle("Final held-out test · paired 95% subject-bootstrap intervals", weight="bold")
    for ext in ("png", "pdf"):
        fig.savefig(output / f"final_test_paired.{ext}", dpi=240, bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(interval_rows).to_csv(output / "plotted_paired_comparisons.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--freeze", action="store_true", help="Verify inputs and save protocol without reading test values")
    action.add_argument("--evaluate", action="store_true", help="Run once against the frozen protocol")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--checkpoint-dir", required=True, type=Path)
    parser.add_argument("--report-dir", default=REPORT, type=Path)
    args = parser.parse_args()

    root = data_root(override=args.data_root)
    private = root / "model_outputs" / "final_test" / "frozen_20pct"
    private.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    protocol_path = args.report_dir / "protocol.json"
    completed = private / "completion.json"
    torch.set_num_threads(4)
    with pipeline_lock(private / ".lock"), Dataset(root) as dataset, threadpool_limits(limits=4):
        if args.evaluate:
            require(protocol_path.is_file(), "Save the protocol with --freeze before evaluation")
            require(not completed.exists() and not (args.report_dir / "completion.json").exists(),
                    "Held-out evaluation already completed")
        manifest, subjects, cpgs, configs, dae_run = inputs(dataset)
        dae, evidence = read_checkpoints(dataset, args.checkpoint_dir, cpgs, configs, dae_run)
        protocol = define_protocol(dataset, manifest, subjects, cpgs, configs, dae_run, evidence)
        if protocol_path.exists():
            require(read_json(protocol_path) == protocol, "Inputs or code differ from the frozen protocol")
        if args.freeze:
            if not protocol_path.exists():
                write_json(protocol_path, protocol)
            print(f"Protocol frozen at {protocol_path}. Test profiles were not read.", flush=True)
            return

        cpu = fit_cpu(dataset, cpgs, configs)
        print("All fitted CPU estimators and verified DAE checkpoints are fixed. Opening test profiles.", flush=True)
        totals, by_seed, comparisons, masks = score_test(dataset, private, subjects, cpgs, configs, cpu, dae)
        totals.to_csv(args.report_dir / "comparison.csv", index=False)
        by_seed.to_csv(args.report_dir / "results_by_seed.csv", index=False)
        comparisons.to_csv(args.report_dir / "paired_comparisons.csv", index=False)
        save_plots(args.report_dir, totals, comparisons)
        completion = {
            "protocol": file_record(protocol_path), "scored_model_context_seed_jobs": len(by_seed),
            "masked_cells_per_model_context": MASKED_PER_SEED * len(MASK_SEEDS), "masks": masks,
            "test_subjects": N_TEST, "cpu_fit_subjects": N_TRAIN, "dae_retrained": False,
            "model_selection_used_test": False, "test_loaded_after_cpu_fit": True,
            "public_outputs": {p.name: file_record(p) for p in sorted(args.report_dir.iterdir()) if p.is_file()},
        }
        write_json(args.report_dir / "completion.json", completion)
        write_json(completed, completion)
    print(totals[["role", "method", "rmse", "improvement_pct"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()

"""Generate CPU-compatible DAE tables and figures from saved masked predictions."""

import numpy as np
import pandas as pd

from src.data.storage import file_record, read_json, temporary_target, write_json
from src.evaluation.metrics import r2_scores
from src.experiments.reporting import (FINAL, aggregate, archive, csv, detailed_results, flat, lines,
                                       plot_path, write_predictions)
from src.experiments.runner import key

LABELS = {"top10k": "10k", "top75k": "75k"}


def history_frame(run, selected):
    all_rows = []
    for context, candidates in run.config["architectures"].items():
        for params in candidates:
            chosen = any(r["context"] == context and r["params"] == params for r in selected.values())
            for fold in range(1, run.config["cv"]["folds"] + 1):
                root = run.out / "training" / f"cv{fold}" / context / key(params)[:12]
                for phase in ("inner", "refit"):
                    state = read_json(root / phase / "fit.json")
                    all_rows.extend(dict(row, fold=fold, context=context, architecture=params["name"], chosen=chosen,
                                         phase=phase, condition="normal", selected_epoch=state["selected_epoch"])
                                    for row in state["history"])
    for role, model in selected.items():
        for condition in ("normal", "shuffled"):
            state = read_json(run.out / "training" / condition / model["context"] / "fit.json")
            all_rows.extend(dict(row, fold=0, context=model["context"], architecture=model["params"]["name"],
                                 chosen=True, phase="final", condition=condition, role=role,
                                 selected_epoch=state["selected_epoch"]) for row in state["history"])
    return pd.DataFrame(all_rows)


def figures(run, records, pooled, selected, history):
    directory = run.out / "figures"
    directory.mkdir(exist_ok=True)
    primary = pooled[pooled["stage"] == "validation"].sort_values("feature_count")
    labels = primary["context"].map(LABELS)
    plot_path(directory, "feature_scale", primary, "DAE performance by input context", "Context CpGs",
              "Validation RMSE at 20%", lambda ax: ax.bar(labels, primary["rmse"], color=["#28677B", "#B3663A"]))

    choice = history[(history["phase"] == "inner") & history["chosen"]].copy()
    choice["training_rmse"] = np.sqrt(choice["train_mse"])
    choice = choice.groupby(["context", "epoch"], as_index=False).agg(
        train_rmse=("training_rmse", "mean"), inner_stop_rmse=("inner_stop_rmse", "mean"),
        folds_at_epoch=("fold", "nunique"))
    curve = choice.melt(id_vars=["context", "epoch", "folds_at_epoch"], var_name="loss", value_name="rmse")
    curve["series"] = curve["context"].map(LABELS) + " " + curve["loss"].map(
        {"train_rmse": "training corruption", "inner_stop_rmse": "inner stopping"})
    plot_path(directory, "training_loss", curve, "Training and inner stopping reconstruction losses",
              "Epoch", "Reconstruction RMSE", lambda ax: lines(ax, curve, "epoch", "rmse", "series"))

    tuning = pooled[pooled["stage"] == "tune"].sort_values(["context", "bottleneck"])
    tuning = tuning.assign(architecture=tuning["name"] + " · " + tuning["bottleneck"].astype(int).astype(str))
    plot_path(directory, "tuning", tuning, "DAE architecture selection", "Architecture and bottleneck",
              "Pooled outer-fold RMSE", lambda ax: lines(ax, tuning, "architecture", "rmse", "context"))

    ordinary = pooled[pooled["stage"].isin(("validation", "sensitivity"))].sort_values(["context", "rate"])
    curve = ordinary[["context", "rate", "rmse"]].rename(columns={"context": "series"})
    baseline = ordinary.drop_duplicates("rate")[["rate", "baseline_rmse"]].rename(columns={"baseline_rmse": "rmse"})
    curve = pd.concat([curve, baseline.assign(series="matched mean")], ignore_index=True)
    plot_path(directory, "missingness", curve, "DAE missingness sensitivity", "Masked target fraction",
              "Validation RMSE", lambda ax: lines(ax, curve, "rate", "rmse", "series"))
    plot_path(directory, "relative_improvement", ordinary, "DAE improvement over the matched mean",
              "Masked target fraction", "RMSE improvement (%)",
              lambda ax: lines(ax, ordinary, "rate", "improvement_pct", "context"))

    controls = pooled[pooled["stage"].isin(("validation", "controls"))].copy()
    controls["condition_order"] = controls["condition"].map({"normal": 0, "shuffled": 1})

    def control_lines(ax):
        lines(ax, controls, "condition_order", "improvement_pct", "context")
        ax.set_xticks([0, 1], ["Normal", "Shuffled"])
        ax.axhline(0, ls="--", color="#888888", lw=1)

    plot_path(directory, "negative_control", controls, "DAE shuffled negative control", "Validation data",
              "RMSE improvement over matching mean (%)", control_lines)

    edges = np.linspace(0, 1, 51)
    cpg_distribution, subject_distribution = [], []
    for role, configuration in selected.items():
        context = configuration["context"]
        batch = [r for r in records if r["spec"]["stage"] == "validation" and r["spec"]["role"] == role]
        histogram = np.zeros((50, 50), dtype=np.int64)
        subject, feature = zip(*(archive(run.out, r) for r in batch), strict=True)
        subjects, features = np.sum(subject, axis=0), np.sum(feature, axis=0)
        cpg_distribution.append(pd.DataFrame({"context": context, "value": r2_scores(features)}))
        subject_distribution.append(pd.DataFrame({
            "context": context, "value": np.sqrt(np.divide(
                subjects[:, 1], subjects[:, 0], out=np.full(len(subjects), np.nan), where=subjects[:, 0] > 0))
        }))
        for record in batch:
            with np.load(run.out / record["spec"]["case"], allow_pickle=False) as case:
                truth = case["truth"]
            with np.load(run.out / record["archive"], allow_pickle=False) as result:
                prediction = result["prediction"]
            histogram += np.histogram2d(truth, prediction, bins=(edges, edges))[0].astype(np.int64)
        i, j = np.indices(histogram.shape)
        data = pd.DataFrame({"truth_bin_left": edges[i.ravel()], "prediction_bin_left": edges[j.ravel()],
                             "count": histogram.ravel()})

        def density(ax):
            from matplotlib.colors import LogNorm

            colors = ax.pcolormesh(edges, edges, histogram.T, cmap="viridis", norm=LogNorm())
            ax.plot([0, 1], [0, 1], "--", color="#e87448", linewidth=1)
            ax.set_aspect("equal")
            ax.figure.colorbar(colors, ax=ax, label="Masked cells")

        plot_path(directory, f"true_vs_predicted_{context}", data, f"DAE validation predictions ({LABELS[context]})",
                  "True beta", "Predicted beta", density)

    for filename, source, label in (
        ("cpg_r2", cpg_distribution, "CpG-wise R²"), ("subject_rmse", subject_distribution, "Subject-wise RMSE")
    ):
        values = pd.concat(source).dropna()
        bins = np.histogram_bin_edges(values["value"], bins=40)
        histograms = []
        for context, group in values.groupby("context"):
            counts, _ = np.histogram(group["value"], bins=bins)
            histograms.append(pd.DataFrame({"context": context, "left": bins[:-1], "right": bins[1:],
                                            "count": counts}))
        data = pd.concat(histograms, ignore_index=True)

        def distribution(ax):
            for context, group in data.groupby("context"):
                ax.stairs(group["count"], bins, label=LABELS[context])
            ax.legend(frameon=False)

        plot_path(directory, filename, data, f"DAE validation {label} distribution", label, "Count", distribution)


def results_text(run, pooled, selected):
    source = "Official GSE40279" if run.data.manifest["provenance"] == "geo_download" else "SYNTHETIC SMOKE ONLY"
    result = [
        "# Denoising autoencoder methods and results", "", f"Dataset: {source}.",
        "",
        "The tied-weight network reconstructs beta profiles from centered observed inputs and separate "
        "natural and artificial missingness indicators. Loss is computed on artificial omissions only. "
        "The common experiment masks the top-10k targets and preserves observed context at 75k.",
        "",
        "Architecture selection used training-only subject-level CV and pooled masked reconstruction RMSE. "
        "Inner training splits determined stopping epochs, then fresh outer fits scored their held-out "
        "folds. Final fits used the median selected epoch and independent validation masks. "
        "The shuffled control refit the frozen settings with independent within-CpG permutations.",
        "", "## Selected configurations", "",
        "| Context | Architecture | Bottleneck | Refit epochs | CV RMSE |", "| --- | --- | ---: | ---: | ---: |",
    ]
    result.extend(f"| {r['context']} | {r['params']['name']} | {r['params']['bottleneck']} | "
                  f"{r['refit_epochs']} | {r['rmse']:.6f} |" for r in selected.values())
    result += ["", "## Independent validation and shuffled controls", "",
               "| Context | Condition | Masked | RMSE | Matched mean RMSE | Improvement |",
               "| --- | --- | ---: | ---: | ---: | ---: |"]
    frame = pooled[pooled["stage"].isin(FINAL)].sort_values(["context", "condition", "rate"])
    result.extend(f"| {r.context} | {r.condition} | {r.rate:.0%} | {r.rmse:.6f} | "
                  f"{r.baseline_rmse:.6f} | {r.improvement_pct:.2f}% |" for r in frame.itertuples())
    result += ["", "CV target identities may vary by fold. The architecture search was bounded. "
               "Paired subject-level intervals capture observed validation-cohort variability "
               "conditional on the fitted models. The final held-out partition stayed locked."]
    with temporary_target(run.out / "DAE_RESULTS.md") as pending:
        pending.write_text("\n".join(result) + "\n", encoding="utf-8")


def make_reports(run, selected):
    records = run.store.records()
    subset = [r for r in records if r["spec"]["method"] == "dae"]
    fingerprint = key({"jobs": [r["checksum"] for r in records], "selected": selected,
                       "code": file_record(run.out / "run_manifest.json")})
    index = run.out / "report_manifest.json"
    if index.exists():
        saved = read_json(index)
        if saved["fingerprint"] == fingerprint and all(
            (run.out / name).exists() and file_record(run.out / name) == expected
            for name, expected in saved["files"].items()
        ):
            print("Verified existing DAE reports and predictions", flush=True)
            return
    groups = aggregate(run, records)
    pooled = pd.DataFrame([row for row, _, _ in groups if row["method"] == "dae"])
    if not pooled["complete"].all():
        raise RuntimeError("Cannot publish results with incomplete CV or validation groups")
    folds = pd.DataFrame([flat(row) for row in subset if row["spec"]["stage"] == "tune"])
    validation = pooled[pooled["stage"].isin(FINAL)]
    cv = pooled[pooled["stage"] == "tune"]
    tables = {
        "cv_fold_results": folds,
        "cv_summary": cv,
        "tuning_results": cv,
        "feature_scale_comparison": validation[validation["stage"] == "validation"],
        "experiment_summary": validation,
        "missingness_sensitivity": validation[validation["condition"] == "normal"],
        "shuffled_control_results": validation[validation["stage"].isin(("validation", "controls"))],
        "training_history": history_frame(run, selected),
    }
    for name, table in tables.items():
        csv(run.out / f"{name}.csv", table)
    detailed_results(run.out, run.out, subset)
    write_predictions(run.out, run.out, subset, selected)
    figures(run, subset, pooled, selected, tables["training_history"])
    results_text(run, pooled, selected)
    names = ([f"{name}.csv" for name in tables] + [
        "featurewise_results.csv", "subjectwise_results.csv", "validation_predictions.csv.gz",
        "oof_predictions.parquet", "DAE_RESULTS.md",
    ])
    names.extend(p.relative_to(run.out).as_posix() for p in sorted((run.out / "figures").iterdir()))
    write_json(index, {"fingerprint": fingerprint, "files": {name: file_record(run.out / name) for name in names}})

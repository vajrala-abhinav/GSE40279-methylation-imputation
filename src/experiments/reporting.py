"""Export pooled OOF/validation results, paired comparisons, and report figures."""

import gzip
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv
import pyarrow.parquet

from src.data.feature_ranking import FEATURE_SETS
from src.data.storage import file_record, read_json, temporary_target, write_json
from src.evaluation.bootstrap import paired_rmse
from src.evaluation.metrics import r2_scores, relative_rmse, summary
from .runner import METHODS, key

LABELS = {"mean": "Training mean", "knn": "KNN / PCA-KNN",
          "svd": "Inductive SVD", "regression": "Group-excluded PC ridge"}
DESCRIPTIONS = {
    "mean": "Each prediction is the corresponding training CpG mean.",
    "knn": ("Neighbors are exclusively fitted training subjects. Raw distances are normalized "
            "Euclidean distances on observed query CpGs. PCA distances use training-mean-centered "
            "projections with missing query contributions set to zero. The grid varies k, PCA "
            "dimension, Euclidean/cosine distance where applicable, and uniform/inverse-distance weights."),
    "svd": ("An eigendecomposition of the centered training subject Gram matrix produces the "
            "feature loadings. Each query estimates latent scores by ridge least squares restricted "
            "to observed CpGs, and then reconstructs the target CpGs."),
    "regression": ("Targets are partitioned into four interleaved groups by training rank. A "
                   "training PCA basis compresses the predictor space. The entire outcome group "
                   "is removed from that group's predictor scores in training and inference. "
                   "Training score scales normalize the per-subject ridge penalty."),
}
CV = {"screen", "tune", "confirm"}
FINAL = {"validation", "sensitivity", "controls"}


def csv(path, rows):
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    with temporary_target(path) as pending:
        frame.to_csv(pending, index=False)


def archive(out, row):
    with np.load(out / row["archive"], allow_pickle=False) as data:
        return data["subject"], data["feature"]


def identity(spec):
    return {k: v for k, v in spec.items() if k not in {"case", "fold", "seed", "feature_count"}}


def flat(row):
    spec = row["spec"]
    params = spec["params"]
    return {
        **{k: v for k, v in spec.items() if k != "params"},
        "config_id": key([spec["method"], spec["context"], params])[:12],
        "params": json.dumps(params, sort_keys=True),
        **params,
        **{k: v for k, v in row.items() if k not in {"spec", "checksum"}},
    }


def aggregate(runner, records):
    grouped = defaultdict(list)
    for row in records:
        grouped[key(identity(row["spec"]))].append(row)
    groups = []
    for rows in grouped.values():
        rows.sort(key=lambda row: (row["spec"]["fold"], row["spec"]["seed"]))
        spec = rows[0]["spec"]
        arrays = [archive(runner.out, row) for row in rows]
        if spec["stage"] in CV:
            subjects = {}
            for row, (sub, _) in zip(rows, arrays, strict=True):
                with np.load(runner.out / row["spec"]["case"], allow_pickle=False) as mask:
                    ids = mask["sample_ids"]
                if set(ids).intersection(subjects):
                    raise RuntimeError("OOF pooling encountered a repeated subject")
                subjects.update(zip(ids, sub, strict=True))
            sub = np.stack([subjects[name] for name in sorted(subjects)])
            feat = np.concatenate([array[1] for array in arrays])
            expected = spec["folds"]
        else:
            sub = np.sum([array[0] for array in arrays], axis=0)
            feat = np.sum([array[1] for array in arrays], axis=0)
            expected = len(runner.mask_config["seeds"])
        report = {k: v for k, v in flat(rows[0]).items() if k not in {
            "case", "archive", "fold", "seed", "method_fit_seconds", "predict_seconds", "shared_fit_seconds"
        }}
        report.update(summary(sub, feat))
        report.update({
            "feature_count_min": min(r["spec"]["feature_count"] for r in rows),
            "feature_count_max": max(r["spec"]["feature_count"] for r in rows),
            "subjects": len(sub), "completed_runs": len(rows), "expected_runs": expected,
            "complete": len(rows) == expected,
            "fold_or_seed_rmse_mean": np.mean([r["rmse"] for r in rows]),
            "fold_or_seed_rmse_sd": np.std([r["rmse"] for r in rows], ddof=1) if len(rows) > 1 else None,
            "prediction_seconds_sum": sum(r["predict_seconds"] for r in rows),
            "shared_fit_seconds": (sum(r["shared_fit_seconds"] for r in rows) if spec["folds"]
                                   else max(r["shared_fit_seconds"] for r in rows)),
            "method_fit_seconds": (sum(r["method_fit_seconds"] for r in rows) if spec["folds"]
                                   else max(r["method_fit_seconds"] for r in rows)),
            "peak_process_rss_mib": max((r["peak_process_rss_mib"] or 0) for r in rows) or None,
        })
        groups.append((report, sub, rows))
    baseline = {}
    for row, sub, _ in groups:
        if row["method"] == "mean" and row["complete"] and row["context"] == "top10k":
            baseline[(row["folds"], row["condition"], row["rate"])] = (row["rmse"], sub)

    for row, sub, _ in groups:
        match = baseline.get((row["folds"], row["condition"], row["rate"]))
        if match and row["complete"]:
            rmse, base = match
            lower, upper, _ = paired_rmse(sub, base, runner.config["paired_bootstrap_seed"],
                                          runner.config["bootstrap_repetitions"])
            row.update(baseline_rmse=rmse, improvement_pct=relative_rmse(row["rmse"], rmse),
                       rmse_delta_vs_mean_lower=lower, rmse_delta_vs_mean_upper=upper)
    return groups


def case_table(out, row, role=None):
    spec = row["spec"]
    with np.load(out / spec["case"], allow_pickle=False) as data:
        subject = pa.array(data["sample_ids"].tolist()).take(pa.array(data["row"]))
        cpg = pa.array(data["cpg_ids"].tolist()).take(pa.array(data["col"]))
        truth = pa.array(data["truth"])
    with np.load(out / row["archive"], allow_pickle=False) as data:
        prediction = pa.array(data["prediction"])
    constant = {
        "stage": spec["stage"], "role": role or spec["role"], "condition": spec["condition"],
        "folds": spec["folds"], "fold": spec["fold"], "mask_seed": spec["seed"],
        "missingness": spec["rate"], "feature_context": spec["context"],
        "feature_count": spec["feature_count"], "target_panel": spec["target_panel"],
        "config_id": flat(row)["config_id"],
    }
    return pa.table({"sample_id": subject, "cpg_id": cpg, "truth": truth,
                     "prediction": prediction,
                     **{k: pa.repeat(v, len(truth)) for k, v in constant.items()}})


def write_predictions(out, directory, records, selected):
    final = [row for row in records if row["spec"]["stage"] in FINAL]
    if final:
        path = directory / "validation_predictions.csv.gz"
        with temporary_target(path) as pending:
            with pending.open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=3,
                                                         mtime=0, filename="") as stream:
                with pa.PythonFile(stream, mode="w") as sink:
                    writer = None
                    try:
                        for row in final:
                            table = case_table(out, row)
                            if writer is None:
                                writer = pyarrow.csv.CSVWriter(sink, table.schema)
                            writer.write_table(table)
                    finally:
                        if writer is not None:
                            writer.close()

    eligible = []
    for row in records:
        spec = row["spec"]
        if spec["stage"] == "confirm":
            eligible.append((row, spec["role"]))
        if spec["stage"] == ("screen" if spec["method"] == "mean" else "tune"):
            eligible.extend((row, role) for role, chosen in selected.items()
                            if spec["context"] == chosen["context"] and spec["params"] == chosen["params"])
    if eligible:
        with temporary_target(directory / "oof_predictions.parquet") as pending:
            first = case_table(out, *eligible[0])
            with pyarrow.parquet.ParquetWriter(pending, first.schema, compression="zstd") as writer:
                writer.write_table(first)
                for pair in eligible[1:]:
                    writer.write_table(case_table(out, *pair))


def detailed_results(out, directory, records):
    feature_tables, subject_tables = [], []
    for row in records:
        spec = row["spec"]
        sub, feat = archive(out, row)
        with np.load(out / spec["case"], allow_pickle=False) as mask:
            sample_ids, cpg_ids = mask["sample_ids"], mask["cpg_ids"]
        detail = {name: flat(row)[name] for name in (
            "stage", "context", "feature_count", "folds", "fold", "seed", "rate",
            "role", "condition", "target_panel", "config_id")
        }
        if spec["stage"] in FINAL or spec["stage"] == "confirm":
            feature_tables.append(pd.DataFrame({
                **detail, "cpg_id": cpg_ids, "n": feat[:, 0].astype(int),
                "rmse": np.sqrt(np.divide(feat[:, 1], feat[:, 0], out=np.full(len(feat), np.nan),
                                          where=feat[:, 0] > 0)),
                "r2": r2_scores(feat),
            }))
        subject_tables.append(pd.DataFrame({
            **detail, "sample_id": sample_ids, "n": sub[:, 0].astype(int),
            "rmse": np.sqrt(np.divide(sub[:, 1], sub[:, 0], out=np.full(len(sub), np.nan),
                                      where=sub[:, 0] > 0)),
        }))
    if feature_tables:
        csv(directory / "featurewise_results.csv", pd.concat(feature_tables, ignore_index=True))
    if subject_tables:
        csv(directory / "subjectwise_results.csv", pd.concat(subject_tables, ignore_index=True))


def plot_path(directory, name, frame, title, x, y, draw):
    fig, ax = plt.subplots(figsize=(7.1, 4.3), layout="constrained")
    ax.set(title=title, xlabel=x, ylabel=y)
    ax.spines[["top", "right"]].set_visible(False)
    draw(ax)
    csv(directory / f"{name}.csv", frame)
    for ext in ("png", "pdf"):
        with temporary_target(directory / f"{name}.{ext}") as pending:
            fig.savefig(pending, dpi=240, bbox_inches="tight")
    plt.close(fig)


def lines(ax, frame, x, y, group):
    for label, data in frame.groupby(group, sort=False):
        data = data.sort_values(x)
        ax.plot(data[x], data[y], marker="o", markersize=4, label=label)
    ax.legend(frameon=False)


def plots(out, directory, method, pooled, folds, primary_records):
    directory = directory / "figures"
    directory.mkdir(exist_ok=True)
    label = LABELS[method]
    screen = pooled[pooled["stage"] == "screen"].sort_values("feature_count")
    if len(screen):
        plot_path(directory, "screening", screen, f"{label} feature-scale screening", "CpG context",
                  "3-fold OOF RMSE", lambda ax: ax.plot(screen["context"], screen["rmse"], marker="o"))
    confirmation = folds[folds["stage"] == "confirm"]
    if len(confirmation):
        plot_path(directory, "fold_performance", confirmation, f"{label} confirmation CV",
                  "Held-out fold", "Fold RMSE", lambda ax: lines(ax, confirmation, "fold", "rmse", "role"))

    tuning = pooled[pooled["stage"] == "tune"].copy()
    if len(tuning):
        parameter = {"knn": "k", "svd": "rank", "regression": "alpha"}[method]
        tuning["series"] = (
            tuning["context"] + " / " + tuning["representation"] if method == "knn" else tuning["context"]
        )
        curve = tuning.groupby(["series", parameter], as_index=False)["rmse"].min()

        def draw(ax):
            lines(ax, curve, parameter, "rmse", "series")
            if parameter == "alpha":
                ax.set_xscale("log")

        plot_path(directory, "tuning", curve, f"{label} tuning curves", parameter,
                  "Minimum 3-fold OOF RMSE", draw)

    normal = pooled[(pooled["role"] == "optimized") & (pooled["condition"] == "normal")
                    & pooled["stage"].isin(("validation", "sensitivity"))].sort_values("rate")
    if len(normal):
        curves = normal[["rate", "rmse", "baseline_rmse"]].melt(
            id_vars="rate", var_name="series", value_name="plotted_rmse")
        curves["series"] = curves["series"].map({"rmse": label, "baseline_rmse": "Matched mean"})
        plot_path(directory, "missingness", curves, f"{label} missingness sensitivity", "Masked fraction",
                  "Validation RMSE", lambda ax: lines(ax, curves, "rate", "plotted_rmse", "series"))

    control = pooled[(pooled["role"] == "optimized") & pooled["stage"].isin(("validation", "controls"))]
    if len(control):
        plot_path(directory, "negative_control", control, f"{label} negative control", "Validation data",
                  "Improvement over matched mean (%)",
                  lambda ax: ax.bar(control["condition"], control["improvement_pct"], color=["#28677B", "#9D5450"]))
        plot_path(directory, "relative_improvement", normal, f"{label} versus training mean",
                  "Masked fraction", "Improvement over matched mean (%)",
                  lambda ax: ax.plot(normal["rate"], normal["improvement_pct"], marker="o"))

    if primary_records:
        histogram = np.zeros((50, 50), dtype=np.int64)
        edges = np.linspace(0, 1, 51)
        for record in primary_records:
            with np.load(out / record["spec"]["case"], allow_pickle=False) as case:
                truth = case["truth"]
            with np.load(out / record["archive"], allow_pickle=False) as data:
                pred = data["prediction"]
            histogram += np.histogram2d(truth, pred, bins=(edges, edges))[0].astype(np.int64)
        i, j = np.indices(histogram.shape)
        data = pd.DataFrame({"truth_bin_left": edges[i.ravel()], "prediction_bin_left": edges[j.ravel()],
                             "count": histogram.ravel()})

        def density(ax):
            from matplotlib.colors import LogNorm

            mesh = ax.pcolormesh(edges, edges, histogram.T, norm=LogNorm(), cmap="viridis")
            ax.plot([0, 1], [0, 1], "--", color="#e87448", linewidth=1)
            ax.figure.colorbar(mesh, ax=ax, label="Masked cells per bin")
            ax.set_aspect("equal")

        plot_path(directory, "true_vs_predicted", data, f"{label} held-out validation predictions",
                  "True beta", "Predicted beta", density)
        subs, feats = zip(*(archive(out, row) for row in primary_records), strict=True)
        sub, feat = np.sum(subs, axis=0), np.sum(feats, axis=0)
        for name, values, xlabel in (
            ("cpg_r2", r2_scores(feat), "CpG-wise R²"),
            ("subject_rmse", np.sqrt(sub[:, 1] / sub[:, 0]), "Subject-wise RMSE"),
        ):
            finite = values[np.isfinite(values)]
            counts, bins = np.histogram(finite, bins=40)
            frame = pd.DataFrame({"left": bins[:-1], "right": bins[1:], "count": counts})
            plot_path(directory, name, frame, f"{label} {xlabel} distribution", xlabel, "Count",
                      lambda ax: ax.stairs(counts, bins, fill=True, color="#28677B"))


def method_report(directory, method, pooled, selected):
    screening = pooled[pooled["stage"] == "screen"].sort_values("feature_count")
    robustness = pooled[pooled["stage"].isin(FINAL)].sort_values(["role", "condition", "rate"])
    lines_ = [
        f"# {LABELS[method]}", "", DESCRIPTIONS[method], "",
        "The shared three-fold training-only design uses fold-specific rankings and a paired "
        "top-10k target panel. Age balances folds. Five-fold confirmation evaluates frozen settings "
        "with independently constructed folds. The test partition remains locked.", "",
        "## Four-context screening", "",
        "| Context | Pooled OOF RMSE | Fold RMSE SD |", "| --- | ---: | ---: |",
    ]
    lines_ += [f"| {r.context} | {r.rmse:.6f} | {r.fold_or_seed_rmse_sd:.6f} |"
               for r in screening.itertuples()]
    lines_ += ["", "## Selected configurations", ""]
    for role, model in selected.items():
        confirm = pooled[(pooled["stage"] == "confirm") & (pooled["role"] == role)]
        value = f"{confirm['rmse'].iloc[0]:.6f}" if len(confirm) and confirm["complete"].iloc[0] else "pending"
        lines_.append(f"- **{role}** uses `{model['context']}` with `{json.dumps(model['params'], sort_keys=True)}`. "
                      f"Selection RMSE was {model['rmse']:.6f} and five-fold confirmation RMSE was {value}.")
    lines_ += ["", "## Independent validation and negative controls", "",
               "| Role | Data | Masked | RMSE | Matched mean RMSE | Improvement |",
               "| --- | --- | ---: | ---: | ---: | ---: |"]
    lines_ += [f"| {r.role} | {r.condition} | {r.rate:.0%} | {r.rmse:.6f} | "
               f"{getattr(r, 'baseline_rmse', float('nan')):.6f} | "
               f"{getattr(r, 'improvement_pct', float('nan')):.2f}% |"
               for r in robustness.itertuples() if r.complete]
    if len(robustness):
        peak = robustness["peak_process_rss_mib"].dropna()
        peak_text = f"{peak.max():.0f} MiB" if len(peak) else "unavailable on this platform"
        lines_ += ["", "## Runtime and limitations", "",
                   f"Process high-water RSS during validation was {peak_text}. The result tables contain "
                   "shared fitting, method-specific fitting, and query times. Shared timings apply to "
                   "multiple candidates in a context. Timings reflect cache reuse and execution order.",
                   "",
                   "The bounded screening and tuning grid does not establish a global optimum. Five-fold "
                   "confirmation reuses the training cohort and is descriptive after selection. Individual "
                   "subjects are the resampling units. The paired intervals are conditional on the fitted "
                   "models and exclude between-cohort and model-selection uncertainty."]
    with temporary_target(directory / "report.md") as pending:
        pending.write_text("\n".join(lines_) + "\n", encoding="utf-8")


def paired_validation(runner, groups):
    matched = defaultdict(list)
    for row, subjects, runs in groups:
        if row["complete"] and row["stage"] in FINAL:
            case_ids = tuple(run["spec"]["case"] for run in runs)
            block = (row["role"], row["condition"], row["rate"], case_ids)
            matched[block].append((row, subjects))
    comparisons = []
    for (role, condition, rate, _), group in matched.items():
        group.sort(key=lambda pair: METHODS.index(pair[0]["method"]))
        for (a, subjects_a), (b, subjects_b) in combinations(group, 2):
            lo, hi, _ = paired_rmse(subjects_a, subjects_b,
                                     runner.config["paired_bootstrap_seed"],
                                     runner.config["bootstrap_repetitions"])
            comparisons.append(dict(role=role, condition=condition, rate=rate, method_a=a["method"],
                                    method_b=b["method"], context_a=a["context"], context_b=b["context"],
                                    rmse_a_minus_b=a["rmse"] - b["rmse"], lower=lo, upper=hi,
                                    subjects=len(subjects_a)))
    csv(runner.out / "paired_validation_comparisons.csv", comparisons)


def make_reports(runner, selected):
    records = runner.store.records()
    groups = aggregate(runner, records)
    paired_validation(runner, groups)
    means_by_case = {row["spec"]["case"]: row["rmse"] for row in records
                    if row["spec"]["method"] == "mean" and row["spec"]["context"] == "top10k"}
    failures = [read_json(path) for path in sorted((runner.out / "failures").glob("*.json"))]
    csv(runner.out / "failures.csv", [dict(**r["spec"], error=r["error"], detail=r["detail"]) for r in failures]
        if failures else pd.DataFrame(columns=["stage", "method", "context", "error", "detail"]))
    all_pooled = pd.DataFrame([row for row, _, _ in groups])
    csv(runner.out / "comparison_cv.csv", all_pooled[all_pooled["stage"].isin(CV)])
    csv(runner.out / "comparison_validation.csv", all_pooled[all_pooled["stage"].isin(FINAL)])
    for method in METHODS:
        directory = runner.out / method
        directory.mkdir(exist_ok=True)
        subset = [r for r in records if r["spec"]["method"] == method]
        pooled = all_pooled[all_pooled["method"] == method].copy()
        individual_rows = []
        for record in subset:
            row = flat(record)
            baseline = means_by_case.get(record["spec"]["case"])
            if baseline is not None:
                row.update(baseline_rmse=baseline, improvement_pct=relative_rmse(row["rmse"], baseline))
            individual_rows.append(row)
        individual = pd.DataFrame(individual_rows)
        cv = individual[individual["stage"].isin(CV)]
        report_stamp = directory / "report_manifest.json"
        fingerprint = key({"source": file_record(Path(__file__)), "selected": selected[method],
                           "rows": [r["checksum"] for r in subset]})
        if report_stamp.exists():
            prior = read_json(report_stamp)
            if prior["fingerprint"] == fingerprint and all(
                    (directory / path).exists() and file_record(directory / path) == entry
                    for path, entry in prior["files"].items()):
                print(f"reports {method}: verified existing exports", flush=True)
                continue
        csv(directory / "cv_fold_results.csv", cv)
        csv(directory / "cv_summary.csv", pooled[pooled["stage"].isin(CV)])
        csv(directory / "screening_results.csv", pooled[pooled["stage"] == "screen"])
        csv(directory / "tuning_results.csv", pooled[pooled["stage"] == "tune"])
        csv(directory / "experiment_summary.csv", pooled)
        csv(directory / "oof_archive_index.csv", cv)
        csv(directory / "missingness_sensitivity.csv",
            pooled[(pooled["role"] == "optimized") & pooled["stage"].isin(("validation", "sensitivity"))])
        csv(directory / "shuffled_control_results.csv",
            pooled[(pooled["role"] == "optimized") & pooled["stage"].isin(("validation", "controls"))])
        write_json(directory / "selected_model_config.json", {
            "method": method, "configurations": selected[method],
            "description": DESCRIPTIONS[method],
            "prediction_clipping": [0, 1], "settings": runner.config, "masks": runner.mask_config,
            "target_panel": "top10k, selected within fold for CV and from all training for validation",
        })
        primary = [r for r in subset if r["spec"]["stage"] == "validation" and r["spec"]["role"] == "optimized"]
        detailed_results(runner.out, directory, subset)
        write_predictions(runner.out, directory, subset, selected[method])
        plots(runner.out, directory, method, pooled, cv, primary)
        method_report(directory, method, pooled, selected[method])
        write_json(report_stamp, {
            "fingerprint": fingerprint,
            "files": {p.relative_to(directory).as_posix(): file_record(p)
                      for p in directory.rglob("*") if p.is_file() and p != report_stamp},
        })
        print(f"reports {method}: wrote tables, predictions, and figures", flush=True)
    write_json(runner.out / "completion.json", {
        "successful_jobs": len(records), "failed_jobs": len(failures),
        "incomplete_groups": int((~all_pooled["complete"]).sum()),
        "final_test_evaluated": False,
    })

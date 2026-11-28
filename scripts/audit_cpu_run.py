"""Verify a completed GSE40279 CPU run without fitting a model."""

import argparse
from collections import Counter
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.controls import load_control, verify_marginals
from src.data.feature_ranking import feature_sizes, rank_eligible, summarize_training
from src.data.loaders import Dataset, select_rows_and_columns
from src.data.storage import file_record, read_json, write_json
from src.experiments.design import MaskCase, split_folds, verify_dataset

METHODS = ("mean", "knn", "svd", "regression")


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def case_arrays(case_path, expected):
    with np.load(case_path, allow_pickle=False) as actual:
        for name, values in {
            "sample_ids": expected.sample_ids, "cpg_ids": expected.cpg_ids,
            "row": expected.row, "col": expected.col, "truth": expected.truth,
        }.items():
            check(np.array_equal(actual[name], values), f"Case mismatch in {case_path}: {name}")


def audit_folds(dataset, out, source_config, run_config):
    metadata = dataset.load_metadata("train")
    master = dataset.load_methylation("train", "master")
    specifications = {}
    fold_results = []
    for k in (run_config["screen_folds"], run_config["confirm_folds"]):
        assignment = pd.read_csv(out / f"cv_{k}fold_assignments.csv")
        check(assignment["sample_id"].is_unique and set(assignment["sample_id"]) == set(master.sample_ids),
              f"{k}-fold assignments must cover every training subject once")
        folds, bins = split_folds(metadata, k, run_config["fold_seed"] + k, run_config["age_quantiles"])
        for i, (fit, held) in enumerate(folds, 1):
            check(not np.intersect1d(fit, held).size, f"Overlapping fit and held-out rows in CV{k} fold {i}")
            subjects = tuple(master.sample_ids[row] for row in held)
            saved = assignment[assignment["fold"] == i]
            check(set(subjects) == set(saved["sample_id"]), f"Deterministic fold replay mismatch at CV{k} fold {i}")
            check((saved["age_strata"] == bins).all(), f"Age strata mismatch at CV{k} fold {i}")
            ranking = rank_eligible(summarize_training(master.values, master.cpg_ids, fit, source_config["qc"]))
            path = out / "folds" / f"cv{k}_fold{i}" / "training_ranking.npz"
            stamp = read_json(path.with_suffix(".json"))
            check(stamp["artifact"] == file_record(path), f"Ranking checksum mismatch for {path}")
            with np.load(path, allow_pickle=False) as frozen:
                for key, field in (("cpg_ids", "cpg_id"), ("variance", "train_variance"),
                                   ("means", "train_mean"), ("missing_fraction", "train_missing_fraction")):
                    check(np.array_equal(frozen[key], ranking[field].to_numpy()), f"Ranking mismatch in {path}: {key}")
            sizes = feature_sizes(len(ranking), source_config["features"])
            targets = tuple(ranking["cpg_id"].iloc[:sizes["top10k"]])
            cols = np.array([dataset._probe_columns[cpg] for cpg in targets])
            values = select_rows_and_columns(master.values, held, cols)
            seed = run_config["fold_mask_seed"] + k * 100 + i
            case = MaskCase.create(subjects, targets, values, seed, source_config["masks"]["primary_rate"])
            ref = f"cases/cv{k}_fold{i}.npz"
            case_arrays(out / ref, case)
            specifications[ref] = {"sizes": sizes, "seed": seed, "rate": source_config["masks"]["primary_rate"]}
            fold_results.append(dict(folds=k, fold=i, fit_subjects=len(fit), held_subjects=len(held),
                                     age_strata=bins, hidden_cells=len(case.truth), eligible=len(ranking)))
            print(f"Audited CV{k} fold {i}: training-only ranking and held-out mask", flush=True)
    return specifications, fold_results


def audit_validation(dataset, out, config):
    ordinary = {part: dataset.load_methylation(part, "top10k") for part in ("train", "validation")}
    shuffled = {part: load_control(dataset, part, "top10k") for part in ordinary}
    for part in ordinary:
        verify_marginals(ordinary[part], shuffled[part])
    cases = {}
    for condition, matrix in (("normal", ordinary["validation"]), ("shuffled", shuffled["validation"])):
        for rate in config["rates"]:
            if condition == "shuffled" and rate != config["primary_rate"]:
                continue
            for seed in config["seeds"]:
                mask = dataset.load_mask("validation", "target10k", rate, seed)
                check((mask.sample_ids, mask.cpg_ids) == (matrix.sample_ids, matrix.cpg_ids),
                      "Validation mask axes differ from the frozen target panel")
                case = MaskCase.create(matrix.sample_ids, matrix.cpg_ids, matrix.values, seed, rate, mask.hidden)
                ref = f"cases/{condition}_validation_{rate}_s{seed}.npz"
                case_arrays(out / ref, case)
                cases[ref] = dict(rate=rate, seed=seed)
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--run", help="Run directory name under model_outputs/cpu; defaults to latest.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    with Dataset(args.data_root) as dataset, threadpool_limits(limits=4):
        manifest = verify_dataset(dataset)
        location = dataset.root / "model_outputs" / "cpu"
        out = location / (args.run or read_json(location / "latest.json")["path"])
        run = read_json(out / "run_manifest.json")
        check(run["input_manifest"] == manifest, "CPU run was associated with a different input manifest")
        completion = read_json(out / "completion.json")
        check(not completion["final_test_evaluated"], "Completion record indicates final-test evaluation")
        selected = read_json(out / "selected_configurations.json")
        source_config = manifest["config"]
        cv, fold_results = audit_folds(dataset, out, source_config, run["config"])
        validation = audit_validation(dataset, out, source_config["masks"])
        all_cases = cv | validation
        test_subjects = set(dataset.load_metadata("test")["sample_id"])
        expected_subjects = {
            "validation": set(dataset.load_metadata("validation")["sample_id"]),
            "train": set(dataset.load_metadata("train")["sample_id"]),
        }
        paths = {p.relative_to(out).as_posix() for p in (out / "cases").glob("*.npz")}
        check(paths == set(all_cases), "Unexpected or missing saved mask case")
        for name in all_cases:
            path = out / name
            check(file_record(path) == read_json(path.with_suffix(".json")), f"Case checksum mismatch: {name}")
            with np.load(path, allow_pickle=False) as case:
                ids = set(case["sample_ids"])
            check(ids.isdisjoint(test_subjects) and ids <= expected_subjects["train" if name in cv else "validation"],
                  f"Case contains an out-of-split subject: {name}")

        stages = Counter()
        contexts = Counter()
        target_specs = manifest["features"]["feature_sizes"]
        for path in sorted((out / "runs").glob("*.json")):
            job = read_json(path)
            spec = job["spec"]
            stage, name, context = spec["stage"], spec["case"], spec["context"]
            intended = all_cases[name]
            check((spec["seed"], spec["rate"]) == (intended["seed"], intended["rate"]),
                  f"Job seed/rate disagrees with shared case: {path.name}")
            if stage in {"screen", "tune", "confirm"}:
                check(name == f"cases/cv{spec['folds']}_fold{spec['fold']}.npz"
                      and spec["target_panel"] == "fold_top10k"
                      and spec["feature_count"] == intended["sizes"][context],
                      f"CV job does not use the intended fold context: {path.name}")
            else:
                chosen = selected[spec["method"]][spec["role"]]
                check(name == f"cases/{spec['condition']}_validation_{spec['rate']}_s{spec['seed']}.npz"
                      and spec["target_panel"] == "target10k" and spec["folds"] == spec["fold"] == 0
                      and spec["feature_count"] == target_specs[context]
                      and (context, spec["params"]) == (chosen["context"], chosen["params"]),
                      f"Validation/control job differs from its frozen configuration: {path.name}")
                if spec["role"] == "controlled75k":
                    check(context == "top75k" and spec["feature_count"] == 75000,
                          "Controlled 75k did not use exactly 75,000 context features")
            archive = out / job["archive"]
            check(file_record(archive) == job["checksum"], f"Prediction archive checksum mismatch: {archive}")
            with np.load(archive, allow_pickle=False) as pred, np.load(out / name, allow_pickle=False) as case:
                residual = pred["prediction"].astype(np.float64) - case["truth"]
                check(len(residual) == job["masked_cells"] and np.isfinite(residual).all()
                      and np.isclose(np.sqrt(np.mean(residual ** 2)), job["rmse"], atol=1e-12, rtol=0)
                      and np.isclose(np.mean(np.abs(residual)), job["mae"], atol=1e-12, rtol=0)
                      and np.isclose(np.mean(residual), job["bias"], atol=1e-12, rtol=0),
                      f"Saved masked predictions disagree with job metrics: {path.name}")
            stages[stage] += 1
            contexts[f"{stage}/{spec['method']}/{context}"] += 1

        check(sum(stages.values()) == completion["successful_jobs"] and not completion["failed_jobs"]
              and not completion["incomplete_groups"] and not list((out / "failures").glob("*.json")),
              "Completion metadata disagrees with saved jobs")
        exports = {}
        for method in METHODS:
            report = out / method
            files = read_json(report / "report_manifest.json")["files"]
            for rel, expected in files.items():
                check(file_record(report / rel) == expected, f"Export checksum mismatch: {method}/{rel}")
            exports[method] = len(files)

        audit = {
            "run_signature": run["signature"], "status": "passed", "folds": fold_results,
            "jobs_verified_by_stage": dict(stages), "jobs_by_context": dict(contexts),
            "case_count": len(all_cases), "method_exports_verified": exports,
            "control_marginals_verified_cpgs_per_split": len(dataset.load_feature_ids("top10k")),
            "control_split_seeds": manifest["controls"]["seeds"], "validation_target_panel": "target10k",
            "final_test_ids_found_in_cases": 0, "models_fitted_during_audit": 0,
        }
    write_json(args.output, audit)
    print(f"Verified {sum(stages.values())} jobs, {len(all_cases)} shared mask cases, and "
          f"{sum(exports.values())} exports. No model fitting or final-test evaluation.", flush=True)


if __name__ == "__main__":
    main()

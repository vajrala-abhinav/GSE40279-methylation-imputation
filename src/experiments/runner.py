"""Execute, checkpoint, and select KNN, SVD, PCR, and training-mean experiments."""

import hashlib
import itertools
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.data.controls import load_control
from src.data.feature_ranking import FEATURE_SETS
from src.data.loaders import select_rows_and_columns
from src.data.storage import PROJECT, digest, file_record, read_json, write_json
from src.evaluation.bootstrap import paired_rmse
from src.evaluation.metrics import masked_metrics, summary
from .design import Design, MaskCase, save_npz
from .fit import FittedContext, Query, rank_needed

METHODS = ("mean", "knn", "svd", "regression")
CONTEXT_ORDER = ("top75k", "top10k", "top50pct", "full")


def key(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def run_signature(dataset, config):
    sources = list((PROJECT / "src" / "data").glob("*.py"))
    for name in ("baseline", "knn", "svd", "regression"):
        sources.append(PROJECT / "src" / "methods" / f"{name}.py")
    for name in ("metrics", "bootstrap"):
        sources.append(PROJECT / "src" / "evaluation" / f"{name}.py")
    for name in ("runner", "design", "fit"):
        sources.append(Path(__file__).parent / f"{name}.py")
    return key({"dataset": digest(dataset.root / "dataset_manifest.json"), "config": config,
                "code": {str(p.relative_to(PROJECT)): digest(p) for p in sources}})


def parameter_grid(method, config):
    if method == "knn":
        grid = config["tuning"][method]
        rows = [dict(representation=representation, k=k, metric="euclidean",
                     weighting=weight, **({"dimensions": 20} if representation == "pca" else {}))
                for representation, k, weight in itertools.product(
                    ("raw", "pca"), grid["k"], grid["weights"])]
        rows += [dict(representation="pca", k=10, dimensions=dims, metric=metric, weighting=weight)
                 for dims, metric, weight in itertools.product(
                     grid["pca_dimensions"], grid["pca_metrics"], grid["weights"])]
        return list({key(row): row for row in rows}.values())
    if method == "svd":
        return [dict(rank=rank, alpha=alpha) for rank, alpha in itertools.product(
            config["tuning"][method]["ranks"], config["tuning"][method]["alphas"])]
    if method == "regression":
        return [dict(dimensions=dims, alpha=alpha) for dims, alpha in itertools.product(
            config["tuning"][method]["dimensions"], config["tuning"][method]["alphas"])]
    return [{}]


def peak_rss_mib():
    try:
        import resource
        import sys
    except ImportError:
        return None
    high = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return high / 1024 ** (2 if sys.platform == "darwin" else 1)


class Store:
    def __init__(self, out):
        self.out = out
        for directory in ("runs", "cases", "failures"):
            (out / directory).mkdir(parents=True, exist_ok=True)

    def case(self, label, case):
        path = self.out / "cases" / f"{label}.npz"
        marker = path.with_suffix(".json")
        if not (path.exists() and marker.exists() and file_record(path) == read_json(marker)):
            save_npz(path, sample_ids=np.array(case.sample_ids), cpg_ids=np.array(case.cpg_ids),
                     row=case.row, col=case.col, truth=case.truth)
            write_json(marker, file_record(path))
        return path.relative_to(self.out).as_posix()

    def paths(self, spec):
        base = self.out / "runs" / key(spec)[:20]
        return base.with_suffix(".json"), base.with_suffix(".npz")

    def complete(self, spec):
        stamp, archive = self.paths(spec)
        if not (stamp.exists() and archive.exists()):
            return False
        record = read_json(stamp)
        return record["spec"] == spec and record["checksum"] == file_record(archive)

    def save(self, spec, case, prediction, seconds, shared_seconds, fit_seconds):
        result, archive = self.paths(spec)
        subject, feature = masked_metrics(case.truth, prediction, case.row, case.col,
                                          len(case.sample_ids), len(case.cpg_ids))
        save_npz(archive, prediction=prediction, subject=subject, feature=feature)
        row = {"spec": spec, **summary(subject, feature), "predict_seconds": seconds,
               "shared_fit_seconds": shared_seconds, "method_fit_seconds": fit_seconds,
               "peak_process_rss_mib": peak_rss_mib(),
               "archive": archive.relative_to(self.out).as_posix(), "checksum": file_record(archive)}
        write_json(result, row)
        (self.out / "failures" / result.name).unlink(missing_ok=True)
        return row

    def failed(self, spec, exc):
        stamp, _ = self.paths(spec)
        write_json(self.out / "failures" / stamp.name,
                   {"spec": spec, "error": type(exc).__name__, "detail": str(exc)})
        print(f"FAILED {spec}: {exc}", flush=True)

    def records(self):
        return [read_json(path) for path in sorted((self.out / "runs").glob("*.json"))]


class Experiments:
    def __init__(self, dataset, manifest, config, out, signature):
        self.design = Design(dataset, manifest, config, out, signature)
        self.dataset = dataset
        self.manifest = manifest
        self.config = config
        self.out = out
        self.store = Store(out)
        self.mask_config = manifest["config"]["masks"]

    def run_group(self, train, cases, fetch):
        """Each item is a shared mask case and a list of jobs for one fitting context."""
        work = [(case, [spec for spec in specs if not self.store.complete(spec)])
                for case, specs in cases]
        work = [(case, specs) for case, specs in work if specs]
        if not work:
            return
        all_specs = [spec for _, specs in work for spec in specs]
        targets = len(work[0][0].cpg_ids)
        try:
            started = time.perf_counter()
            fitted = FittedContext(train(), targets, [(s["method"], s["params"]) for s in all_specs])
            if fitted.rank:
                _ = fitted.basis
            shared_seconds = time.perf_counter() - started
        except (ValueError, MemoryError, np.linalg.LinAlgError) as exc:
            for spec in all_specs:
                self.store.failed(spec, exc)
            return

        fit_times = {}
        for case, specs in work:
            try:
                started = time.perf_counter()
                values, ids, cpgs = fetch(specs[0])
                query = Query(fitted, case.mask(values, ids, cpgs[:targets]))
                query_seconds = time.perf_counter() - started
            except (ValueError, MemoryError, np.linalg.LinAlgError) as exc:
                for spec in specs:
                    self.store.failed(spec, exc)
                continue
            for spec in specs:
                method, params = spec["method"], spec["params"]
                try:
                    fit_key = key([method, params])
                    if method == "regression" and fit_key not in fit_times:
                        started = time.perf_counter()
                        fitted.regression(params["dimensions"], params["alpha"])
                        fit_times[fit_key] = time.perf_counter() - started
                    started = time.perf_counter()
                    predictions = query.predict(method, params)[case.row, case.col]
                    prediction = np.clip(predictions, 0, 1).astype(np.float32, copy=False)
                    record = self.store.save(spec, case, prediction,
                                             time.perf_counter() - started + query_seconds,
                                             shared_seconds, fit_times.get(fit_key, 0))
                    if spec["stage"] != "tune":
                        label = (f"fold {spec['fold']}" if spec["fold"] else
                                 f"rate {spec['rate']:.0%} seed {spec['seed']}")
                        print(f"{spec['stage']} {method}/{spec['context']}/{spec['role']} {label}: "
                              f"RMSE {record['rmse']:.6f}", flush=True)
                except (ValueError, MemoryError, np.linalg.LinAlgError) as exc:
                    self.store.failed(spec, exc)

    def cross_validate(self, stage, k, assignments):
        folds = self.design.folds(k)
        master = self.design.master
        for context in CONTEXT_ORDER:
            configs = assignments.get(context, [])
            if not configs:
                continue
            for i, (fit, held) in enumerate(folds, 1):
                columns, ranked, sizes, case, seed = self.design.fold_data(k, i, fit, held)
                count = sizes[context]
                reference = self.store.case(f"cv{k}_fold{i}", case)
                specs = [
                    dict(stage=stage, method=method, params=params, context=context,
                         feature_count=count, folds=k, fold=i, seed=seed,
                         rate=self.mask_config["primary_rate"], role=role,
                         target_panel="fold_top10k", condition="normal", case=reference)
                    for method, params, role in configs
                ]
                for spec in specs:
                    if rank_needed(spec["method"], spec["params"]) > min(len(fit) - 1, count):
                        self.store.failed(spec, ValueError("Rank exceeds fold-training dimensions"))
                specs = [spec for spec in specs
                         if rank_needed(spec["method"], spec["params"]) <= min(len(fit) - 1, count)]
                self.run_group(
                    lambda: select_rows_and_columns(master.values, fit, columns[:count]),
                    [(case, specs)],
                    lambda _: (select_rows_and_columns(master.values, held, columns[:count]),
                               case.sample_ids, ranked[:count]),
                )
                if stage == "tune":
                    print(f"tune {context} fold {i}: {len(specs)} candidate jobs addressed", flush=True)

    def baseline(self):
        self.cross_validate("screen", self.config["screen_folds"],
                            {"top10k": [("mean", {}, "screen")]})

    def screen(self):
        self.cross_validate("screen", self.config["screen_folds"], {
            name: [(method, self.config["screen"][method], "screen") for method in METHODS]
            for name in FEATURE_SETS
        })

    def candidates(self, stage, method):
        grouped = defaultdict(list)
        for row in self.store.records():
            spec = row["spec"]
            if spec["stage"] == stage and spec["method"] == method:
                grouped[(spec["context"], key(spec["params"]))].append(row)
        results = []
        for (context, _), rows in grouped.items():
            k = self.config["screen_folds"]
            if {r["spec"]["fold"] for r in rows} != set(range(1, k + 1)):
                continue
            per_subject = {}
            for row in sorted(rows, key=lambda r: r["spec"]["fold"]):
                with np.load(self.out / row["archive"], allow_pickle=False) as prediction:
                    with np.load(self.out / row["spec"]["case"], allow_pickle=False) as case:
                        per_subject.update(zip(case["sample_ids"], prediction["subject"], strict=True))
            if len(per_subject) != len(self.design.training):
                raise RuntimeError("OOF predictions must cover every training subject exactly once")
            subjects = np.stack([per_subject[name] for name in sorted(per_subject)])
            rmse = float(np.sqrt(subjects[:, 1].sum() / subjects[:, 0].sum()))
            results.append({"context": context, "params": rows[0]["spec"]["params"],
                            "rmse": rmse, "subjects": subjects})
        return results

    def choose(self, candidates):
        if not candidates:
            raise RuntimeError("No candidate completed every selection fold")
        best = min(candidates, key=lambda row: row["rmse"])
        acceptable = []
        for row in candidates:
            _, _, se = paired_rmse(row["subjects"], best["subjects"],
                                   self.config["paired_bootstrap_seed"],
                                   self.config["bootstrap_repetitions"])
            delta = row["rmse"] - best["rmse"]
            if delta <= min(se, self.config["max_indifference_fraction"] * best["rmse"]) + 1e-12:
                acceptable.append(row)

        def complexity(row):
            params = row["params"]
            return (FEATURE_SETS.index(row["context"]), params.get("rank", params.get("dimensions", 0)),
                    -params.get("alpha", 0), -params.get("k", 0), row["rmse"])

        selected = min(acceptable, key=complexity)
        return {name: selected[name] for name in ("context", "params", "rmse")} | {
            "min_rmse": best["rmse"], "one_se_capped_indifference": True,
        }

    def tune(self):
        assignments = defaultdict(list)
        screening = {}
        for method in METHODS[1:]:
            choices = self.candidates("screen", method)
            noncommon = [row for row in choices if row["context"] != "top75k"]
            chosen = self.choose(noncommon) if noncommon else None
            contexts = ["top75k"] + ([chosen["context"]] if chosen else [])
            screening[method] = contexts
            for context in contexts:
                assignments[context].extend((method, params, "tune")
                                            for params in parameter_grid(method, self.config))
        write_json(self.out / "tuned_contexts.json", screening)
        self.cross_validate("tune", self.config["screen_folds"], assignments)

    def select(self):
        chosen = {}
        for method in METHODS:
            candidates = self.candidates("screen" if method == "mean" else "tune", method)
            chosen[method] = {
                "optimized": self.choose(candidates),
                "controlled75k": self.choose([r for r in candidates if r["context"] == "top75k"]),
            }
        write_json(self.out / "selected_configurations.json", chosen)
        return chosen

    def confirm(self, selected):
        tasks = defaultdict(list)
        for method, variants in selected.items():
            for role, row in variants.items():
                tasks[row["context"]].append((method, row["params"], role))
        self.cross_validate("confirm", self.config["confirm_folds"], tasks)

    def validate(self, selected, stages):
        seeds = self.mask_config["seeds"]
        primary = self.mask_config["primary_rate"]
        for condition in ("normal", "shuffled"):
            stage_jobs = ("validation", "sensitivity") if condition == "normal" else ("controls",)
            active = set(stages).intersection(stage_jobs)
            if not active:
                continue
            panel = (self.dataset.load_methylation("validation", "top10k") if condition == "normal"
                     else load_control(self.dataset, "validation", "top10k"))
            jobs = defaultdict(list)
            for rate in self.mask_config["rates"]:
                stage = ("controls" if condition == "shuffled" else
                         ("validation" if rate == primary else "sensitivity"))
                if stage not in active or condition == "shuffled" and rate != primary:
                    continue
                for seed in seeds:
                    mask = self.dataset.load_mask("validation", "target10k", rate, seed)
                    if mask.cpg_ids != panel.cpg_ids or mask.sample_ids != panel.sample_ids:
                        raise RuntimeError("Frozen validation mask axes differ from the target panel")
                    case = MaskCase.create(panel.sample_ids, panel.cpg_ids, panel.values,
                                           seed, rate, mask.hidden)
                    case_path = self.store.case(f"{condition}_validation_{rate}_s{seed}", case)
                    for method, variants in selected.items():
                        for role, row in variants.items():
                            if role != "optimized" and stage != "validation":
                                continue
                            context = row["context"]
                            jobs[context].append((case, dict(
                                stage=stage, method=method, params=row["params"], context=context,
                                feature_count=len(self.dataset.load_feature_ids(context)), folds=0, fold=0,
                                seed=seed, rate=rate, role=role, target_panel="target10k",
                                condition=condition, case=case_path,
                            )))
            for context, context_jobs in jobs.items():
                tasks = {}
                for case, spec in context_jobs:
                    tasks.setdefault(spec["case"], (case, []))[1].append(spec)

                def load(split):
                    return (self.dataset.load_methylation(split, context) if condition == "normal"
                            else load_control(self.dataset, split, context))

                validation = None

                def fetch(_):
                    nonlocal validation
                    if validation is None:
                        validation = load("validation")
                    return validation.values, validation.sample_ids, validation.cpg_ids

                self.run_group(lambda: load("train").values, list(tasks.values()), fetch)

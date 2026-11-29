"""Select and evaluate DAEs using the shared GSE40279 experiment contracts."""

from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from src.data.controls import permute_columns, verify_marginals
from src.data.loaders import Methylation
from src.data.storage import PROJECT, digest, read_json, write_json
from src.experiments.design import MaskCase
from src.experiments.runner import Store, key
from src.methods.baseline import mean_prediction
from .data import CONTEXTS
from .model import fit, predict, training_means

ROLES = {"top10k": "optimized", "top75k": "controlled75k"}


def split_inner(fit_rows, fraction, seed):
    n_stop = max(2, int(np.ceil(fraction * len(fit_rows))))
    if len(fit_rows) - n_stop < 2:
        raise ValueError("Not enough outer-fit subjects for a separate inner stopping split")
    order = np.random.default_rng(seed).permutation(fit_rows)
    return np.sort(order[n_stop:]), np.sort(order[:n_stop])


@dataclass(frozen=True)
class RunInfo:
    signature: str
    manifest: dict


def run_info(data, config, device):
    modules = [*Path(__file__).parent.glob("*.py"),
               PROJECT / "src" / "experiments" / "design.py",
               PROJECT / "src" / "experiments" / "reporting.py",
               PROJECT / "src" / "experiments" / "runner.py",
               PROJECT / "src" / "evaluation" / "metrics.py",
               PROJECT / "src" / "evaluation" / "bootstrap.py",
               PROJECT / "src" / "data" / "controls.py"]
    versions = {module.__name__: str(module.__version__) for module in (torch, np, pd)}
    manifest = {
        "data": digest(data.directory / "manifest.json"), "config": config, "software": versions,
        "device": str(device), "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "code": {p.relative_to(PROJECT).as_posix(): digest(p) for p in modules},
        "roles": {"cv": "frozen training cohort, outer-fold selection and inner training-only stopping",
                  "validation": "frozen independent validation", "predictors": "methylation only",
                  "final_test": "locked and absent from export"},
    }
    return RunInfo(key({k: v for k, v in manifest.items() if k != "gpu"}), manifest)


class DAEExperiments:
    def __init__(self, data, config, output, device):
        self.data = data
        self.config = config
        self.out = output
        self.device = device
        self.store = Store(output)
        self.mask_config = data.manifest["masks"]
        self.targets = data.sizes["top10k"]
        self.training = config["training"]

    def _case(self, path, case):
        return self.store.case(path, case)

    def _evaluate(self, spec, case, values, model=None, status=None, means=None):
        if self.store.complete(spec):
            return
        start = time.perf_counter()
        if model is not None:
            visible = case.mask(values, case.sample_ids, case.cpg_ids)
            prediction = predict(model, visible, case, self.training["batch_size"], self.device)
        else:
            prediction = mean_prediction(means, len(values), self.targets)[case.row, case.col]
        record = self.store.save(spec, case, prediction, time.perf_counter() - start, 0,
                                 status["fit_seconds_this_invocation"] if status else 0)
        print(f"{spec['stage']} {spec['method']}/{spec['context']} "
              f"{spec['params'].get('name', 'baseline')} fold {spec['fold']} seed {spec['seed']}: "
              f"RMSE {record['rmse']:.6f}", flush=True)

    def cross_validate(self):
        settings = self.config["cv"]
        seed = self.config["seed"]
        rate = self.mask_config["primary_rate"]
        train_ids = self.data.ids["train"]
        fold_rows = []
        for i, fold in enumerate(self.data.folds, 1):
            outer_fit = np.asarray(fold["fit"])
            outer_held = np.asarray(fold["held"])
            inner_fit, inner_stop = split_inner(outer_fit, settings["inner_fraction"], seed + i)
            partitions = {"outer_fit": outer_fit, "outer_held": outer_held,
                          "inner_fit": inner_fit, "inner_stop": inner_stop}
            for name, indices in partitions.items():
                fold_rows.extend({"fold": i, "split": name, "sample_id": train_ids[row]} for row in indices)
            for context in CONTEXTS:
                outer_values, cpg_ids = self.data.cv_values(i, context, outer_fit)
                inner_fit_positions = np.searchsorted(outer_fit, inner_fit)
                inner_stop_positions = np.searchsorted(outer_fit, inner_stop)
                outer_held_values, _ = self.data.cv_values(i, context, outer_held)
                arrays = {
                    "outer_fit": outer_values, "outer_held": outer_held_values,
                    "inner_fit": outer_values[inner_fit_positions], "inner_stop": outer_values[inner_stop_positions],
                }
                outer_case = MaskCase.create(tuple(train_ids[row] for row in outer_held), cpg_ids[:self.targets],
                                             arrays["outer_held"][:, :self.targets], fold["seed"], rate)
                inner_case = MaskCase.create(tuple(train_ids[row] for row in inner_stop), cpg_ids[:self.targets],
                                             arrays["inner_stop"][:, :self.targets], seed + 9900 + i, rate)
                base = dict(stage="tune", context=context, feature_count=len(cpg_ids), folds=settings["folds"],
                            fold=i, seed=fold["seed"], rate=rate, role=ROLES[context],
                            target_panel="fold_top10k", condition="normal", case=self._case(f"cv{i}", outer_case))
                if context == "top10k":
                    self._evaluate(dict(base, method="mean", params={}), outer_case, arrays["outer_held"],
                                   means=training_means(arrays["outer_fit"]))
                for arch in self.config["architectures"][context]:
                    path = self.out / "training" / f"cv{i}" / context / key(arch)[:12]
                    _, inner = fit(arrays["inner_fit"], cpg_ids, self.targets, arch, self.training,
                                   self.device, seed + 100 * i, path / "inner", settings["max_epochs"],
                                   stopping={**settings, "case": inner_case, "visible": inner_case.mask(
                                       arrays["inner_stop"], inner_case.sample_ids, inner_case.cpg_ids)})
                    network, status = fit(arrays["outer_fit"], cpg_ids, self.targets, arch, self.training,
                                          self.device, seed + 200 * i, path / "refit", inner["selected_epoch"])
                    spec = dict(base, method="dae", params=arch)
                    self._evaluate(spec, outer_case, arrays["outer_held"], network, status)
        from src.experiments.reporting import csv

        csv(self.out / "cv_subject_assignments.csv", fold_rows)

    def select(self):
        folds = self.config["cv"]["folds"]
        records = self.store.records()
        selected = {}
        for context in CONTEXTS:
            candidates = []
            for arch in self.config["architectures"][context]:
                matching = [r for r in records if r["spec"]["stage"] == "tune"
                            and r["spec"]["method"] == "dae" and r["spec"]["context"] == context
                            and r["spec"]["params"] == arch]
                if {r["spec"]["fold"] for r in matching} != set(range(1, folds + 1)):
                    raise RuntimeError(f"Incomplete CV for {context}/{arch['name']}")
                cells = sum(r["masked_cells"] for r in matching)
                rmse = (sum(r["rmse"] ** 2 * r["masked_cells"] for r in matching) / cells) ** 0.5
                epochs = [read_json(self.out / "training" / f"cv{i}" / context / key(arch)[:12]
                                    / "inner" / "fit.json")["selected_epoch"] for i in range(1, folds + 1)]
                candidates.append({"context": context, "params": arch, "rmse": rmse, "fold_epochs": epochs,
                                   "refit_epochs": max(1, int(np.median(epochs) + 0.5))})
            selected[ROLES[context]] = min(candidates, key=lambda row: (
                row["rmse"], row["params"]["hidden"], row["params"]["bottleneck"], row["params"]["name"]))
        selected_path = self.out / "selected_model_config.json"
        if selected_path.exists() and read_json(selected_path) != selected:
            raise RuntimeError("Frozen DAE configuration differs from the current selection")
        write_json(selected_path, selected)
        return selected

    def validate(self, selected):
        primary = self.mask_config["primary_rate"]
        all_cpg_ids = self.data.cpg_ids
        for condition in ("normal", "shuffled"):
            values = dict(self.data.values)
            if condition == "shuffled":
                for part in ("train", "validation"):
                    original = Methylation(values[part], self.data.ids[part], all_cpg_ids)
                    shuffled = permute_columns(original, part, self.data.manifest["control_seeds"][part])
                    verify_marginals(original, shuffled)
                    values[part] = shuffled.values
            targets = training_means(values["train"][:, :self.targets])
            cases = {}
            rates = self.mask_config["rates"] if condition == "normal" else [primary]
            for rate in rates:
                for seed in self.mask_config["seeds"]:
                    case = self.data.validation_case(values["validation"], rate, seed)
                    name = self._case(f"{condition}_validation_{rate}_s{seed}", case)
                    stage = ("controls" if condition == "shuffled" else
                             ("validation" if rate == primary else "sensitivity"))
                    base = dict(stage=stage, folds=0, fold=0, seed=seed, rate=rate, condition=condition,
                                target_panel="target10k", case=name)
                    cases[rate, seed] = (case, base)
                    self._evaluate(dict(base, method="mean", context="top10k", feature_count=self.targets,
                                        params={}, role="optimized"), case, values["validation"], means=targets)

            for role, chosen in selected.items():
                context, arch = chosen["context"], chosen["params"]
                features = self.data.sizes[context]
                network, status = fit(values["train"][:, :features], all_cpg_ids[:features],
                                      self.targets, arch, self.training, self.device, self.config["seed"],
                                      self.out / "training" / condition / context, chosen["refit_epochs"])
                for case, base in cases.values():
                    spec = dict(base, method="dae", context=context, feature_count=features, params=arch, role=role)
                    self._evaluate(spec, case, values["validation"][:, :features], network, status)

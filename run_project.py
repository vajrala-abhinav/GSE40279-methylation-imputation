"""Run the resumable GSE40279 CPU experiments."""

import argparse
from importlib.metadata import version
from pathlib import Path
from platform import python_version

import yaml
from threadpoolctl import threadpool_limits

from src.data.loaders import Dataset
from src.data.pipeline import load_config, prepare
from src.data.storage import PROJECT, data_root, pipeline_lock, read_json, write_json
from src.experiments.design import verify_dataset
from src.experiments.runner import Experiments, run_signature

STAGES = ("verify", "baseline", "screen", "tune", "confirm", "validation",
          "sensitivity", "controls", "report", "cpu-all")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=STAGES, default="cpu-all")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--config", type=Path, default=PROJECT / "config" / "cpu.yaml")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    root = data_root(override=args.data_root)
    path = root / "dataset_manifest.json"
    saved = read_json(path) if path.is_file() else None
    required = ([item["path"] for item in saved["sources"].values()] + list(saved["artifacts"])
                if saved else [])
    missing = [name for name in required if not (root / name).is_file()]
    if not saved or missing:
        print(f"Restoring missing prepared dataset artifacts at {root}: "
              f"{', '.join(missing[:5]) or 'dataset manifest'}", flush=True)
        prepare(root, saved["config"] if saved else load_config())

    with Dataset(root) as dataset, threadpool_limits(limits=config["threads"]):
        manifest = verify_dataset(dataset)
        signature = run_signature(dataset, config)
        out = root / "model_outputs" / "cpu" / signature[:16]
        out.mkdir(parents=True, exist_ok=True)
        with pipeline_lock(out / ".lock"):
            write_json(out / "run_manifest.json", {
                "signature": signature, "config": config, "input_manifest": manifest,
                "software": {"python": python_version(), **{
                    pkg: version(pkg) for pkg in (
                        "numpy", "scipy", "pandas", "scikit-learn", "pyarrow", "matplotlib", "threadpoolctl"
                    )
                }},
                "roles": {"cv": "training only", "robustness": "independent validation only",
                          "test": "locked"},
            })
            write_json(root / "model_outputs" / "cpu" / "latest.json", {"path": out.name})
            print(f"CPU outputs: {out}", flush=True)
            runner = Experiments(dataset, manifest, config, out, signature)
            runner.design.verify_training_ranking()

            stage = args.stage
            if stage in {"cpu-all", "baseline"}:
                runner.baseline()
            if stage in {"cpu-all", "screen"}:
                runner.screen()
            if stage in {"cpu-all", "tune"}:
                runner.tune()
                runner.select()
            if stage in {"cpu-all", "confirm", "validation", "sensitivity", "controls", "report"}:
                selected = read_json(out / "selected_configurations.json")
            if stage in {"cpu-all", "confirm"}:
                runner.confirm(selected)
            if stage in {"cpu-all", "validation", "sensitivity", "controls"}:
                runner.validate(selected, ("validation", "sensitivity", "controls")
                                if stage == "cpu-all" else (stage,))
            if stage in {"cpu-all", "report"}:
                from src.experiments.reporting import make_reports

                make_reports(runner, selected)


if __name__ == "__main__":
    main()

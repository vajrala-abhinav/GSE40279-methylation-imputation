"""Verify a Colab export or run the resumable 10k and 75k GPU DAE experiments."""

import argparse
import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dae.data import ColabData, DEFAULT_CONFIG, config_from, extract_package
from src.data.storage import pipeline_lock, read_json, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("/content/gse40279-dae-data"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    config = config_from(args.config)
    data = (ColabData(args.package, config) if args.package.is_dir()
            else extract_package(args.package, args.cache, config))
    print(f"Verified {data.manifest['partitions']}, {data.sizes}, {len(data._masks)} shared masks "
          f"and {len(data.folds)} training-only folds", flush=True)
    if args.verify_only:
        return
    if not args.output:
        parser.error("--output must point to a persistent experiment directory")
    if data.manifest["provenance"] != "geo_download":
        parser.error("The real experiment runner requires the official GEO export")

    import torch
    from src.dae.run import DAEExperiments, run_info
    from src.dae.report import make_reports

    if not torch.cuda.is_available():
        raise RuntimeError("Colab GPU unavailable. Choose Runtime > Change runtime type > GPU.")
    device = torch.device("cuda")
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    info = run_info(data, config, device)
    output = args.output / f"dae-{info.signature[:16]}"
    output.mkdir(parents=True, exist_ok=True)
    print(f"GPU: {torch.cuda.get_device_name(device)}\nOutput: {output}", flush=True)
    with pipeline_lock(output / ".lock"):
        manifest_path = output / "run_manifest.json"
        previous = read_json(manifest_path) if manifest_path.exists() else {}
        gpu_types = sorted(set(previous.get("gpu_types", ())) | {info.manifest["gpu"]})
        write_json(manifest_path, dict(info.manifest, signature=info.signature, gpu_types=gpu_types))
        write_json(output / "dataset_manifest.json", data.manifest)
        run = DAEExperiments(data, config, output, device)
        run.cross_validate()
        selected = run.select()
        run.validate(selected)
        make_reports(run, selected)


if __name__ == "__main__":
    main()

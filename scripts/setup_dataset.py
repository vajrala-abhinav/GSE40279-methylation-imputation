"""Download, prepare, and verify the GSE40279 data artifacts."""

import argparse
import csv
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.pipeline import DEFAULT_CONFIG, load_config, prepare
from src.data.storage import data_root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-root", type=Path, help="Override METHYLATION_DATA_ROOT")
    parser.add_argument("--local-beta", type=Path, help="Use an already obtained, original beta file")
    parser.add_argument("--local-metadata", type=Path, help="Use an already obtained GEO series matrix")
    args = parser.parse_args()
    if (args.local_beta is None) != (args.local_metadata is None):
        parser.error("Supply both --local-beta and --local-metadata")
    local = None if args.local_beta is None else (args.local_beta, args.local_metadata)
    try:
        cfg = load_config(args.config)
        root = data_root(cfg["data_root"], args.data_root)
        manifest = prepare(root, cfg, local)
    except (OSError, EOFError, ValueError, KeyError, RuntimeError, csv.Error, yaml.YAMLError) as exc:
        parser.exit(1, f"Dataset setup failed: {exc}\n")
    print(f"Manifest: {root / 'dataset_manifest.json'}")
    print(f"Samples: {manifest['master']['samples']}; eligible CpGs: {manifest['features']['eligible_cpgs']}")
    print(f"Splits: {manifest['splits']['counts']}")
    print(f"Raw and generated artifact sizes (bytes): {manifest['raw_bytes']:,} + {manifest['artifact_bytes']:,}")


if __name__ == "__main__":
    main()

"""Build the train/validation-only Colab ZIP from GEO or prepared data."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dae.data import DEFAULT_CONFIG, config_from, export_package, zip_package
from src.dae.restore import restore_from_geo
from src.data.storage import data_root, file_record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--data-root", type=Path)
    source.add_argument("--from-geo", action="store_true", help="Build the frozen subset without a local master matrix")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--zip", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    root = data_root(override=args.data_root)
    dest = args.output or root / "colab_dae"
    archive = args.zip or dest.parent / f"{dest.name}.zip"
    config = config_from(args.config)
    export = restore_from_geo(dest, config) if args.from_geo else export_package(root, dest, config)
    path = zip_package(export, archive)
    print(f"{path}\n{file_record(path)}")


if __name__ == "__main__":
    main()

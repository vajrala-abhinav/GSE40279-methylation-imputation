"""Export train/validation only from prepared GSE40279 data to a Colab ZIP."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dae.data import DEFAULT_CONFIG, config_from, export_package, zip_package
from src.data.storage import data_root, file_record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--zip", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    root = data_root(override=args.data_root)
    dest = args.output or root / "colab_dae"
    archive = args.zip or dest.parent / f"{dest.name}.zip"
    export = export_package(root, dest, config_from(args.config))
    path = zip_package(export, archive)
    print(f"{path}\n{file_record(path)}")


if __name__ == "__main__":
    main()

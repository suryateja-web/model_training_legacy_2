#!/usr/bin/env python3
import argparse
import yaml
from pathlib import Path

def main():
    ap = argparse.ArgumentParser(description="Create Ultralytics dataset YAML from existing names list")
    ap.add_argument("--source", required=True, help="Path to existing data.yaml with names")
    ap.add_argument("--dataset-root", required=True, help="Dataset root (contains images/ and labels/)")
    ap.add_argument("--out", required=True, help="Output dataset yaml path")
    args = ap.parse_args()

    src = Path(args.source)
    data = yaml.safe_load(src.read_text())
    names = data.get("names")
    if names is None:
        raise SystemExit("No 'names' key found in source yaml")

    out = {
        "path": str(Path(args.dataset_root).resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": names,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yaml.safe_dump(out, sort_keys=False, allow_unicode=True))
    print(f"Wrote {out_path}")

if __name__ == "__main__":
    main()

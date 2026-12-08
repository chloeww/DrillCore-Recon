"""Recalculate the published ablation statistics from the original per-scene table."""
import argparse
import csv
from pathlib import Path
from evaluate_section_3_2 import summarize_scenes

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("scene_csv", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
with args.scene_csv.open(encoding="utf-8-sig", newline="") as handle:
    rows = list(csv.DictReader(handle))
for row in rows:
    for key in ("false_bridging_ratio", "bridged_instance_rate", "discontinuity_retention_rate", "intact_surface_support"):
        row[key] = float(row[key] or "nan")
args.output.mkdir(parents=True, exist_ok=True)
summarize_scenes(rows, args.output)

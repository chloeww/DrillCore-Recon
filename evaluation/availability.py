"""Summarize one adjudicated count row per scene, including scenes with zero eligible fractures."""
import argparse
import csv
import json
import math
import statistics
from pathlib import Path


def summarize(path):
    eligible = rgb = colmap = 0
    ratios = [[], []]
    wins = losses = 0
    scenes = set()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            scene = row["scene"]
            n, r, c = (int(row[k]) for k in ("eligible", "rgb", "colmap"))
            if scene in scenes or not (0 <= r <= n and 0 <= c <= n):
                raise ValueError(f"Invalid or duplicate counts for scene {scene}")
            scenes.add(scene)
            if n == 0:
                continue
            eligible += n
            rgb += r
            colmap += c
            ratios[0].append(100*r/n)
            ratios[1].append(100*c/n)
            wins += r > c
            losses += c > r
    if not eligible:
        raise ValueError("At least one eligible fracture is required")
    n = wins + losses
    p = min(1., 2*sum(math.comb(n,k) for k in range(min(wins,losses)+1))/2**n)
    return dict(scenes=len(scenes), applicable=len(ratios[0]), eligible=eligible,
                measurable=[rgb,colmap], pooled_pct=[100*rgb/eligible,100*colmap/eligible],
                scene_mean_pct=list(map(statistics.mean,ratios)),
                scene_sd_pct=[statistics.stdev(x) if len(x)>1 else None for x in ratios],
                rgb_wins=wins,colmap_wins=losses,ties=len(ratios[0])-n,exact_sign_p=p)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("counts", type=Path)
    print(json.dumps(summarize(parser.parse_args().counts),indent=2))


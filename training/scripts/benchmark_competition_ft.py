"""Compare student checkpoints on identical competition-course segments.

Run with the native mjlab Python from training/. Trials always use the existing
corrupted student map and the normal route follower.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

import _setup  # noqa: F401  (make training packages importable)
from evaluation.route import load_route


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
  parser.add_argument("--waypoints", nargs="+", default=["A2", "B1", "C2", "P8", "D1"])
  parser.add_argument("--directions", nargs="+", choices=["outbound", "return"],
                      default=["outbound", "return"])
  parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
  parser.add_argument("--lead-m", type=float, default=0.5)
  parser.add_argument("--segment-m", type=float, default=2.5)
  parser.add_argument("--max-seconds", type=float, default=45.0)
  parser.add_argument("--output", type=Path, default=Path("logs/course_benchmark"))
  args = parser.parse_args()
  known = {item["id"] for item in load_route()["waypoints"]}
  if not set(args.waypoints) <= known or args.segment_m <= 0 or args.max_seconds <= 0:
    parser.error("Invalid waypoint or segment settings")
  if any(not path.is_file() for path in args.checkpoints):
    parser.error("All checkpoints must exist")
  args.output.mkdir(parents=True, exist_ok=True)
  rows = []
  for checkpoint_index, checkpoint in enumerate(args.checkpoints):
    for waypoint in args.waypoints:
      for direction in args.directions:
        for seed in args.seeds:
          trial = args.output / f"{checkpoint_index:02d}_{checkpoint.stem}" / f"{waypoint}_{direction}_{seed}"
          command = [sys.executable, str(Path(__file__).with_name("eval_student_course_route.py")),
                     "--checkpoint", str(checkpoint.resolve()), "--viewer", "none",
                     "--map-mode", "corrupted", "--start-waypoint", waypoint,
                     "--start-direction", direction, "--start-lead-m", str(args.lead_m),
                     "--stop-after-m", str(args.segment_m), "--max-seconds", str(args.max_seconds),
                     "--seed", str(seed), "--output", str(trial)]
          print(f"{checkpoint.name}: {waypoint} {direction} seed {seed}", flush=True)
          result = subprocess.run(command, text=True, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT)
          if result.returncode:
            print(result.stdout[-6000:])
            raise RuntimeError(f"Benchmark trial failed: {command}")
          summary = json.loads((trial / "trial_001_summary.json").read_text())
          rows.append({"checkpoint": str(checkpoint), "waypoint": waypoint,
                       "direction": direction, "seed": seed, "status": summary["status"],
                       "time_s": summary["time_s"], "falls": summary["falls"],
                       "progress_fraction": summary["progress_fraction"],
                       "rms_cross_track_m": summary["rms_cross_track_m"]})
          with (args.output / "results.csv").open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
          print(f"  {summary['status']} in {summary['time_s']} s", flush=True)
  print(f"Results: {args.output / 'results.csv'}")


if __name__ == "__main__":
  main()

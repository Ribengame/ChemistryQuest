from __future__ import annotations

import argparse
import os
import sys

if __package__ in {None, ""}:
    sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from superconductor_engine.material_search_engine import MaterialSearchEngine, SearchConfig
from superconductor_engine.utils import ConsoleDashboard, format_duration, format_int, format_rate


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Physics-only GPU-accelerated superconductivity screening engine."
    )
    parser.add_argument("--materials", type=int, default=1_000_000, help="Total number of materials to scan.")
    parser.add_argument("--batch-size", type=int, default=16_384, help="Materials evaluated per batch.")
    parser.add_argument("--workers", type=int, default=0, help="CPU processes used to pre-generate batches.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed controlling reproducible batch generation.")
    parser.add_argument("--top-k", type=int, default=25, help="How many top candidates to keep in memory.")
    parser.add_argument("--tc-threshold", type=float, default=300.0, help="Minimum Tc for a saved candidate.")
    parser.add_argument(
        "--stability-threshold",
        type=float,
        default=0.58,
        help="Minimum screening stability score for a saved candidate.",
    )
    parser.add_argument("--mu-star", type=float, default=0.10, help="Coulomb pseudopotential used in Tc.")
    parser.add_argument(
        "--output",
        type=str,
        default="candidate_superconductors.csv",
        help="CSV file receiving saved superconducting candidates.",
    )
    parser.add_argument("--force-cpu", action="store_true", help="Disable CUDA and use the CPU fallback.")
    parser.add_argument(
        "--refresh-interval",
        type=float,
        default=0.25,
        help="Seconds between terminal dashboard refreshes.",
    )
    parser.add_argument("--no-clear", action="store_true", help="Do not clear the screen on dashboard refresh.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    dashboard = ConsoleDashboard(refresh_interval=args.refresh_interval, clear_screen=not args.no_clear)
    config = SearchConfig(
        total_materials=args.materials,
        batch_size=args.batch_size,
        top_k=args.top_k,
        mu_star=args.mu_star,
        tc_threshold=args.tc_threshold,
        stability_threshold=args.stability_threshold,
        output_csv=args.output,
        seed=args.seed,
        workers=args.workers,
        force_cpu=args.force_cpu,
    )
    engine = MaterialSearchEngine(config=config, dashboard=dashboard)
    result = engine.run()
    stats = result["stats"]
    top_candidates = result["top_candidates"]

    print("")
    print("Search complete")
    print(f"Device      : {result['device']}")
    print(f"Scanned     : {format_int(stats.scanned_materials)} materials")
    print(f"Elapsed     : {format_duration(stats.elapsed_seconds)}")
    print(f"Avg rate    : {format_rate(stats.average_rate)}")
    print(f"Candidates  : {format_int(stats.candidates_found)}")
    print(f"CSV         : {os.path.abspath(result['output_csv'])}")

    if top_candidates:
        print("")
        print("Top candidates")
        for rank, candidate in enumerate(top_candidates[:10], start=1):
            print(
                f"{rank:02d}. {candidate['formula']} | {candidate['structure']} | "
                f"Tc={candidate['critical_temperature_K']:.2f} K | "
                f"stability={candidate['stability_score']:.3f} | "
                f"lambda={candidate['lambda_ep']:.3f}"
            )
    else:
        print("")
        print("No candidates passed the configured thresholds.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

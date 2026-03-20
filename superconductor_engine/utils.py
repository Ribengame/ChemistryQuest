from __future__ import annotations

import csv
import os
import shutil
import sys
import time
from collections import deque
from dataclasses import dataclass, field

from superconductor_engine.crystal_generator import CRYSTAL_STRUCTURES


CSV_FIELDS = (
    "scan_index",
    "formula",
    "structure",
    "critical_temperature_K",
    "stability_score",
    "lattice_energy_eV",
    "theta_D_K",
    "lambda_ep",
    "dos_fermi",
    "electron_density_a3",
    "density_kg_m3",
    "avg_mass_amu",
    "avg_radius_pm",
    "avg_modulus_gpa",
    "hydrogen_fraction",
    "light_fraction",
    "d_block_fraction",
    "rare_earth_fraction",
    "chemical_strain",
    "bond_strength",
    "packing_fraction",
)


def format_formula(element_indices, stoichiometry, symbol_lookup) -> str:
    parts = []
    for index, amount in zip(element_indices, stoichiometry):
        if index < 0 or amount <= 0:
            continue
        symbol = str(symbol_lookup[index])
        count = int(round(float(amount)))
        parts.append(symbol if count == 1 else f"{symbol}{count}")
    return "".join(parts) if parts else "Unknown"


def structure_name(code: int) -> str:
    return CRYSTAL_STRUCTURES[int(code)]


def format_int(value: int) -> str:
    return f"{value:,}".replace(",", " ")


def format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def format_rate(rate: float) -> str:
    return f"{rate:,.0f}/s".replace(",", " ")


class CandidateCSVWriter:
    def __init__(self, path: str) -> None:
        self.path = path
        self.file = open(path, "w", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.file, fieldnames=CSV_FIELDS)
        self.writer.writeheader()
        self.file.flush()

    def append(self, rows: list[dict[str, float]]) -> None:
        for row in rows:
            self.writer.writerow({field: row.get(field, "") for field in CSV_FIELDS})
        self.file.flush()

    def close(self) -> None:
        self.file.close()


@dataclass
class SearchStats:
    target_materials: int
    scanned_materials: int = 0
    candidates_found: int = 0
    batch_index: int = 0
    batch_size: int = 0
    start_time: float = field(default_factory=time.perf_counter)
    last_batch_seconds: float = 0.0
    ema_rate: float = 0.0

    @property
    def elapsed_seconds(self) -> float:
        return time.perf_counter() - self.start_time

    @property
    def average_rate(self) -> float:
        elapsed = max(self.elapsed_seconds, 1.0e-6)
        return self.scanned_materials / elapsed

    @property
    def current_rate(self) -> float:
        return self.ema_rate or self.average_rate

    @property
    def progress(self) -> float:
        if self.target_materials <= 0:
            return 1.0
        return min(self.scanned_materials / self.target_materials, 1.0)

    @property
    def eta_seconds(self) -> float:
        remaining = max(self.target_materials - self.scanned_materials, 0)
        return remaining / max(self.current_rate, 1.0e-6)


class ConsoleDashboard:
    def __init__(self, refresh_interval: float = 0.25, clear_screen: bool = True) -> None:
        self.refresh_interval = refresh_interval
        self.clear_screen = clear_screen
        self.last_render = 0.0
        self.recent_hits: deque[str] = deque(maxlen=5)

    def add_hits(self, hits: list[str]) -> None:
        for hit in hits:
            self.recent_hits.appendleft(hit)

    def render(
        self,
        stats: SearchStats,
        device_name: str,
        output_csv: str,
        top_candidates: list[dict[str, float]],
        force: bool = False,
    ) -> None:
        now = time.perf_counter()
        if not force and now - self.last_render < self.refresh_interval:
            return
        self.last_render = now

        width = shutil.get_terminal_size((120, 30)).columns
        best = top_candidates[0] if top_candidates else None
        lines = [
            "ChemistryQuest Superconductor Engine",
            "=" * min(width, 120),
            f"Device              : {device_name}",
            f"Target scan         : {format_int(stats.target_materials)} materials",
            f"Scanned             : {format_int(stats.scanned_materials)} ({stats.progress * 100:6.2f}%)",
            f"Current batch       : #{stats.batch_index} ({format_int(stats.batch_size)} materials)",
            f"Scan rate           : {format_rate(stats.current_rate)}",
            f"Average rate        : {format_rate(stats.average_rate)}",
            f"Elapsed             : {format_duration(stats.elapsed_seconds)}",
            f"ETA                 : {format_duration(stats.eta_seconds)}",
            f"Candidates > 300 K  : {format_int(stats.candidates_found)}",
            f"CSV output          : {os.path.abspath(output_csv)}",
        ]

        if best is not None:
            lines.extend(
                [
                    "",
                    "Best candidate",
                    f"  {best['formula']} | {best['structure']} | Tc={best['critical_temperature_K']:.2f} K | "
                    f"lambda={best['lambda_ep']:.3f} | theta_D={best['theta_D_K']:.1f} K | "
                    f"stability={best['stability_score']:.3f}",
                ]
            )
        else:
            lines.extend(["", "Best candidate", "  none yet"])

        lines.append("")
        lines.append("Recent saved hits")
        if self.recent_hits:
            lines.extend([f"  {entry}" for entry in list(self.recent_hits)])
        else:
            lines.append("  none")

        payload = "\n".join(lines)
        if sys.stdout.isatty() and self.clear_screen:
            sys.stdout.write("\033[2J\033[H")
            sys.stdout.write(payload)
            sys.stdout.write("\n")
            sys.stdout.flush()
        else:
            print(payload)


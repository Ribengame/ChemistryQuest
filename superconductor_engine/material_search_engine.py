from __future__ import annotations

import math
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from superconductor_engine.crystal_generator import CrystalGenerator, GeneratedBatch, generate_batch_from_config
from superconductor_engine.gpu_compute import GPUComputeEngine
from superconductor_engine.ranking import merge_ranked_candidates
from superconductor_engine.utils import CandidateCSVWriter, ConsoleDashboard, SearchStats, format_formula, structure_name


@dataclass
class SearchConfig:
    total_materials: int = 1_000_000
    batch_size: int = 16_384
    top_k: int = 25
    mu_star: float = 0.10
    tc_threshold: float = 300.0
    stability_threshold: float = 0.58
    output_csv: str = "candidate_superconductors.csv"
    max_elements: int = 4
    min_elements: int = 2
    stoich_max: int = 12
    seed: int = 42
    workers: int = 0
    prefetch_batches: int = 4
    force_cpu: bool = False


class MaterialSearchEngine:
    def __init__(self, config: SearchConfig, dashboard: ConsoleDashboard | None = None) -> None:
        self.config = config
        self.dashboard = dashboard or ConsoleDashboard()
        self.generator = CrystalGenerator(
            max_elements=config.max_elements,
            min_elements=config.min_elements,
            stoich_max=config.stoich_max,
            seed=config.seed,
        )
        self.compute_engine = GPUComputeEngine(force_cpu=config.force_cpu)
        self.top_candidates: list[dict[str, float]] = []
        self.parallel_fallback_reason = ""

    def _build_candidate_records(
        self,
        batch: GeneratedBatch,
        metrics: dict[str, np.ndarray],
        mask: np.ndarray,
    ) -> list[dict[str, float]]:
        indices = np.flatnonzero(mask)
        records: list[dict[str, float]] = []
        for idx in indices:
            record = {
                "scan_index": int(batch.material_ids[idx]),
                "formula": format_formula(batch.element_indices[idx], batch.stoichiometry[idx], self.generator.symbol_lookup),
                "structure": structure_name(int(batch.structure_codes[idx])),
            }
            for name, values in metrics.items():
                record[name] = float(values[idx])
            records.append(record)
        return records

    def _candidate_mask(self, metrics: dict[str, np.ndarray]) -> np.ndarray:
        return (
            (metrics["critical_temperature_K"] >= self.config.tc_threshold)
            & (metrics["stability_score"] >= self.config.stability_threshold)
            & (metrics["lattice_energy_eV"] <= -3.0)
            & (metrics["lambda_ep"] >= 1.2)
            & (metrics["theta_D_K"] >= 600.0)
        )

    def _yield_batches_parallel(self, total_batches: int):
        generator_config = self.generator.to_config()
        ctx = mp.get_context("spawn")
        try:
            with ProcessPoolExecutor(max_workers=self.config.workers, mp_context=ctx) as executor:
                in_flight = {}
                next_batch_to_submit = 0
                next_batch_to_yield = 0
                prefetch = max(1, self.config.prefetch_batches)

                while next_batch_to_submit < min(total_batches, prefetch):
                    start_index = next_batch_to_submit * self.config.batch_size
                    batch_size = min(
                        self.config.batch_size,
                        self.config.total_materials - start_index,
                    )
                    in_flight[next_batch_to_submit] = executor.submit(
                        generate_batch_from_config,
                        generator_config,
                        batch_size,
                        start_index,
                    )
                    next_batch_to_submit += 1

                while next_batch_to_yield < total_batches:
                    future = in_flight.pop(next_batch_to_yield)
                    payload = future.result()
                    yield GeneratedBatch.from_serializable(payload)

                    if next_batch_to_submit < total_batches:
                        start_index = next_batch_to_submit * self.config.batch_size
                        batch_size = min(
                            self.config.batch_size,
                            self.config.total_materials - start_index,
                        )
                        in_flight[next_batch_to_submit] = executor.submit(
                            generate_batch_from_config,
                            generator_config,
                            batch_size,
                            start_index,
                        )
                        next_batch_to_submit += 1

                    next_batch_to_yield += 1
        except (PermissionError, OSError) as exc:
            self.parallel_fallback_reason = str(exc)
            for batch_index in range(total_batches):
                start_index = batch_index * self.config.batch_size
                batch_size = min(
                    self.config.batch_size,
                    self.config.total_materials - start_index,
                )
                yield self.generator.generate_batch(batch_size=batch_size, start_index=start_index)

    def run(self) -> dict[str, object]:
        stats = SearchStats(target_materials=self.config.total_materials)
        total_batches = math.ceil(self.config.total_materials / self.config.batch_size)
        writer = CandidateCSVWriter(self.config.output_csv)
        batch_stream = (
            self._yield_batches_parallel(total_batches)
            if self.config.workers > 0
            else (
                self.generator.generate_batch(
                    batch_size=min(
                        self.config.batch_size,
                        self.config.total_materials - batch_index * self.config.batch_size,
                    ),
                    start_index=batch_index * self.config.batch_size,
                )
                for batch_index in range(total_batches)
            )
        )

        try:
            for batch_index, batch in enumerate(batch_stream, start=1):
                batch_start = time.perf_counter()
                metrics = self.compute_engine.evaluate_batch(batch, mu_star=self.config.mu_star)
                candidate_mask = self._candidate_mask(metrics)
                new_candidates = self._build_candidate_records(batch, metrics, candidate_mask)

                if new_candidates:
                    writer.append(new_candidates)
                    self.top_candidates = merge_ranked_candidates(
                        self.top_candidates,
                        new_candidates,
                        limit=self.config.top_k,
                    )
                    recent = [
                        f"{row['formula']} | {row['structure']} | Tc={row['critical_temperature_K']:.2f} K"
                        for row in new_candidates[:3]
                    ]
                    self.dashboard.add_hits(recent)

                batch_seconds = max(time.perf_counter() - batch_start, 1.0e-9)
                batch_size = int(batch.stoichiometry.shape[0])
                stats.scanned_materials += batch_size
                stats.candidates_found += len(new_candidates)
                stats.batch_index = batch_index
                stats.batch_size = batch_size
                stats.last_batch_seconds = batch_seconds
                batch_rate = batch_size / batch_seconds
                if stats.ema_rate <= 0.0:
                    stats.ema_rate = batch_rate
                else:
                    stats.ema_rate = 0.25 * batch_rate + 0.75 * stats.ema_rate

                self.dashboard.render(
                    stats=stats,
                    device_name=self.compute_engine.describe(),
                    output_csv=self.config.output_csv,
                    top_candidates=self.top_candidates,
                )
        finally:
            writer.close()

        self.dashboard.render(
            stats=stats,
            device_name=self.compute_engine.describe(),
            output_csv=self.config.output_csv,
            top_candidates=self.top_candidates,
            force=True,
        )
        return {
            "stats": stats,
            "top_candidates": self.top_candidates,
            "device": self.compute_engine.describe(),
            "output_csv": self.config.output_csv,
        }

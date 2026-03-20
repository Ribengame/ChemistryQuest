from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from superconductor_engine.elements_database import DEFAULT_SEARCH_SYMBOLS, build_element_table

CRYSTAL_STRUCTURES = ("cubic", "tetragonal", "orthorhombic", "hexagonal")


@dataclass
class GeneratedBatch:
    material_ids: np.ndarray
    element_indices: np.ndarray
    atomic_numbers: np.ndarray
    masses: np.ndarray
    radii: np.ndarray
    valences: np.ndarray
    electronegativities: np.ndarray
    moduli: np.ndarray
    stoichiometry: np.ndarray
    structure_codes: np.ndarray

    def to_serializable(self) -> dict[str, np.ndarray]:
        return {
            "material_ids": self.material_ids,
            "element_indices": self.element_indices,
            "atomic_numbers": self.atomic_numbers,
            "masses": self.masses,
            "radii": self.radii,
            "valences": self.valences,
            "electronegativities": self.electronegativities,
            "moduli": self.moduli,
            "stoichiometry": self.stoichiometry,
            "structure_codes": self.structure_codes,
        }

    @classmethod
    def from_serializable(cls, payload: dict[str, np.ndarray]) -> "GeneratedBatch":
        return cls(**payload)


class CrystalGenerator:
    def __init__(
        self,
        symbols: tuple[str, ...] | None = None,
        max_elements: int = 4,
        min_elements: int = 2,
        stoich_max: int = 12,
        seed: int = 42,
    ) -> None:
        self.symbols = tuple(symbols or DEFAULT_SEARCH_SYMBOLS)
        self.max_elements = max_elements
        self.min_elements = min_elements
        self.stoich_max = stoich_max
        self.seed = seed
        self.table = build_element_table(self.symbols)
        self.symbol_lookup = self.table["symbols"]
        self._setup_pools()

    def _setup_pools(self) -> None:
        symbol_to_index = {symbol: idx for idx, symbol in enumerate(self.symbol_lookup)}
        atomic_numbers = self.table["atomic_numbers"]

        self.all_pool = np.arange(len(self.symbol_lookup), dtype=np.int16)
        self.h_index = symbol_to_index["H"]
        self.light_pool = np.array(
            [symbol_to_index[s] for s in ("H", "Li", "Be", "B", "C", "N", "O", "Mg", "Al", "Si", "P", "S") if s in symbol_to_index],
            dtype=np.int16,
        )
        self.covalent_pool = np.array(
            [symbol_to_index[s] for s in ("B", "C", "N", "O", "Si", "P", "S", "Se", "Te") if s in symbol_to_index],
            dtype=np.int16,
        )
        self.transition_pool = np.where(
            ((atomic_numbers >= 21) & (atomic_numbers <= 30))
            | ((atomic_numbers >= 39) & (atomic_numbers <= 48))
            | ((atomic_numbers >= 72) & (atomic_numbers <= 80))
        )[0].astype(np.int16)
        self.rare_earth_pool = np.where((atomic_numbers >= 57) & (atomic_numbers <= 71))[0].astype(np.int16)
        self.heavy_pool = np.where((atomic_numbers >= 31) & (atomic_numbers <= 83))[0].astype(np.int16)
        self.main_group_pool = np.where(
            ((atomic_numbers >= 11) & (atomic_numbers <= 20))
            | ((atomic_numbers >= 31) & (atomic_numbers <= 34))
            | ((atomic_numbers >= 49) & (atomic_numbers <= 56))
            | (atomic_numbers >= 81)
        )[0].astype(np.int16)

    def to_config(self) -> dict[str, object]:
        return {
            "symbols": self.symbols,
            "max_elements": self.max_elements,
            "min_elements": self.min_elements,
            "stoich_max": self.stoich_max,
            "seed": self.seed,
        }

    def _choice_from_pool(
        self,
        state: int,
        pool: np.ndarray,
        used: set[int],
        systematic_offset: int,
    ) -> tuple[int, int]:
        source = pool if len(pool) else self.all_pool
        state, random_offset = self._rand_int(state, 0, len(source))
        index = int((systematic_offset + random_offset) % len(source))
        candidate = int(source[index])
        while candidate in used:
            candidate = (candidate + 1) % len(self.symbol_lookup)
        return state, candidate

    @staticmethod
    def _next_state(state: int) -> int:
        return (1664525 * state + 1013904223) & 0xFFFFFFFF

    @classmethod
    def _rand_int(cls, state: int, low: int, high: int) -> tuple[int, int]:
        state = cls._next_state(state)
        return state, low + int(state % max(high - low, 1))

    @classmethod
    def _pick_from_values(cls, state: int, values: tuple[int, ...]) -> tuple[int, int]:
        state, index = cls._rand_int(state, 0, len(values))
        return state, int(values[index])

    def generate_batch(self, batch_size: int, start_index: int = 0) -> GeneratedBatch:
        element_indices = np.full((batch_size, self.max_elements), -1, dtype=np.int16)
        stoichiometry = np.zeros((batch_size, self.max_elements), dtype=np.float32)
        structure_codes = np.zeros(batch_size, dtype=np.int8)
        material_ids = np.arange(start_index, start_index + batch_size, dtype=np.int64)

        for row in range(batch_size):
            global_index = int(material_ids[row])
            state = (self.seed ^ (global_index * 0x9E3779B1)) & 0xFFFFFFFF
            state, family_jitter = self._rand_int(state, 0, 7)
            family = (global_index + family_jitter) % 4
            used: set[int] = set()
            if family == 0:
                # H-rich families over-sample precompressed hydride motifs because
                # they dominate the physically plausible path toward very high Tc.
                state, n_delta = self._rand_int(state, 0, 2)
                n_elements = min(self.max_elements, max(self.min_elements, 2 + n_delta))
                state, structure_codes[row] = self._pick_from_values(state, (0, 3, 0, 1))
                element_indices[row, 0] = self.h_index
                used.add(self.h_index)
                state, hydrogen_count = self._rand_int(state, 4, self.stoich_max + 1)
                base_counts = [hydrogen_count]
                candidates = [self.transition_pool, self.rare_earth_pool, self.covalent_pool, self.heavy_pool]
                for slot in range(1, n_elements):
                    pool = candidates[min(slot - 1, len(candidates) - 1)]
                    state, element_indices[row, slot] = self._choice_from_pool(state, pool, used, global_index + 13 * slot)
                    used.add(int(element_indices[row, slot]))
                    state, count = self._rand_int(state, 1, 4)
                    base_counts.append(count)
            elif family == 1:
                # Covalent light-element networks are useful for large Debye scales.
                state, n_delta = self._rand_int(state, 0, 3)
                n_elements = min(self.max_elements, max(self.min_elements, 2 + n_delta))
                state, structure_codes[row] = self._pick_from_values(state, (3, 1, 0, 3))
                candidates = [self.covalent_pool, self.transition_pool, self.main_group_pool, self.heavy_pool]
                base_counts = []
                for slot in range(n_elements):
                    pool = candidates[min(slot, len(candidates) - 1)]
                    state, element_indices[row, slot] = self._choice_from_pool(
                        state, pool, used, global_index + 17 * (slot + 1)
                    )
                    used.add(int(element_indices[row, slot]))
                    state, count = self._rand_int(state, 1, 7)
                    base_counts.append(count)
            elif family == 2:
                state, n_delta = self._rand_int(state, 0, 3)
                n_elements = min(self.max_elements, max(self.min_elements, 2 + n_delta))
                state, structure_codes[row] = self._pick_from_values(state, (0, 1, 2, 3))
                candidates = [self.transition_pool, self.light_pool, self.main_group_pool, self.rare_earth_pool]
                base_counts = []
                for slot in range(n_elements):
                    pool = candidates[min(slot, len(candidates) - 1)]
                    state, element_indices[row, slot] = self._choice_from_pool(
                        state, pool, used, global_index + 29 * (slot + 1)
                    )
                    used.add(int(element_indices[row, slot]))
                    state, count = self._rand_int(state, 1, 6)
                    base_counts.append(count)
            else:
                state, n_delta = self._rand_int(state, 0, 3)
                n_elements = min(self.max_elements, max(self.min_elements, 2 + n_delta))
                state, structure_code = self._rand_int(state, 0, len(CRYSTAL_STRUCTURES))
                structure_codes[row] = np.int8(structure_code)
                base_counts = []
                for slot in range(n_elements):
                    state, element_indices[row, slot] = self._choice_from_pool(
                        state, self.all_pool, used, global_index + 37 * (slot + 1)
                    )
                    used.add(int(element_indices[row, slot]))
                    state, count = self._rand_int(state, 1, 6)
                    base_counts.append(count)

            divisor = math.gcd(*base_counts) if base_counts else 1
            for slot in range(n_elements):
                stoichiometry[row, slot] = float(base_counts[slot] // max(divisor, 1))

        valid_mask = element_indices >= 0
        atomic_numbers = np.zeros_like(element_indices, dtype=np.int16)
        masses = np.zeros_like(stoichiometry, dtype=np.float32)
        radii = np.zeros_like(stoichiometry, dtype=np.float32)
        valences = np.zeros_like(stoichiometry, dtype=np.float32)
        electronegativities = np.zeros_like(stoichiometry, dtype=np.float32)
        moduli = np.zeros_like(stoichiometry, dtype=np.float32)

        atomic_numbers[valid_mask] = self.table["atomic_numbers"][element_indices[valid_mask]]
        masses[valid_mask] = self.table["atomic_masses"][element_indices[valid_mask]]
        radii[valid_mask] = self.table["atomic_radii_pm"][element_indices[valid_mask]]
        valences[valid_mask] = self.table["valence_electrons"][element_indices[valid_mask]]
        electronegativities[valid_mask] = self.table["electronegativities"][element_indices[valid_mask]]
        moduli[valid_mask] = self.table["elastic_moduli_gpa"][element_indices[valid_mask]]

        return GeneratedBatch(
            material_ids=material_ids,
            element_indices=element_indices,
            atomic_numbers=atomic_numbers,
            masses=masses,
            radii=radii,
            valences=valences,
            electronegativities=electronegativities,
            moduli=moduli,
            stoichiometry=stoichiometry,
            structure_codes=structure_codes,
        )


def generate_batch_from_config(config: dict[str, object], batch_size: int, start_index: int) -> dict[str, np.ndarray]:
    generator = CrystalGenerator(**config)
    return generator.generate_batch(batch_size=batch_size, start_index=start_index).to_serializable()

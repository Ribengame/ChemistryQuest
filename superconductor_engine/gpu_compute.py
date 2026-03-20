from __future__ import annotations

import math

import numpy as np

from superconductor_engine.physics_models import evaluate_materials_cpu

try:
    from numba import cuda

    _NUMBA_CUDA_AVAILABLE = cuda.is_available()
except Exception:
    cuda = None
    _NUMBA_CUDA_AVAILABLE = False

FEATURE_ORDER = (
    "avg_mass_amu",
    "avg_radius_pm",
    "avg_valence",
    "avg_electronegativity",
    "avg_modulus_gpa",
    "electron_density_a3",
    "theta_D_K",
    "lambda_ep",
    "lattice_energy_eV",
    "stability_score",
    "dos_fermi",
    "density_kg_m3",
    "hydrogen_fraction",
    "light_fraction",
    "d_block_fraction",
    "rare_earth_fraction",
    "atom_count",
    "chemical_strain",
    "bond_strength",
    "packing_fraction",
    "critical_temperature_K",
)


if _NUMBA_CUDA_AVAILABLE:

    @cuda.jit
    def _evaluate_materials_kernel(
        atomic_numbers,
        masses,
        radii,
        valences,
        electronegativities,
        moduli,
        stoichiometry,
        structure_codes,
        mu_star,
        out_features,
    ):
        idx = cuda.grid(1)
        if idx >= stoichiometry.shape[0]:
            return

        pi = 3.141592653589793
        hbar_over_kb = 7.638232e-12
        avogadro_kg = 6.02214076e26
        total_atoms = 0.0
        sum_mass = 0.0
        sum_radius = 0.0
        sum_valence = 0.0
        sum_en = 0.0
        sum_modulus = 0.0
        hydrogen_atoms = 0.0
        light_atoms = 0.0
        d_block_atoms = 0.0
        rare_atoms = 0.0

        max_slots = stoichiometry.shape[1]
        for slot in range(max_slots):
            amount = stoichiometry[idx, slot]
            if amount <= 0.0:
                continue
            atomic_number = atomic_numbers[idx, slot]
            total_atoms += amount
            sum_mass += masses[idx, slot] * amount
            sum_radius += radii[idx, slot] * amount
            sum_valence += valences[idx, slot] * amount
            sum_en += electronegativities[idx, slot] * amount
            sum_modulus += moduli[idx, slot] * amount
            if atomic_number == 1:
                hydrogen_atoms += amount
            if atomic_number <= 8:
                light_atoms += amount
            if (21 <= atomic_number <= 30) or (39 <= atomic_number <= 48) or (72 <= atomic_number <= 80):
                d_block_atoms += amount
            if 57 <= atomic_number <= 71:
                rare_atoms += amount

        if total_atoms <= 0.0:
            for feature_idx in range(out_features.shape[1]):
                out_features[idx, feature_idx] = 0.0
            return

        avg_mass = sum_mass / total_atoms
        avg_radius = sum_radius / total_atoms
        avg_valence = sum_valence / total_atoms
        avg_en = sum_en / total_atoms
        avg_modulus = sum_modulus / total_atoms

        radius_var = 0.0
        en_var = 0.0
        valence_total = 0.0
        for slot in range(max_slots):
            amount = stoichiometry[idx, slot]
            if amount <= 0.0:
                continue
            weight = amount / total_atoms
            radius_delta = radii[idx, slot] - avg_radius
            en_delta = electronegativities[idx, slot] - avg_en
            radius_var += radius_delta * radius_delta * weight
            en_var += en_delta * en_delta * weight
            valence_total += valences[idx, slot] * amount

        radius_mismatch = math.sqrt(radius_var) / max(avg_radius, 1.0)
        en_spread = math.sqrt(en_var)

        pair_weight_sum = 0.0
        bond_sum = 0.0
        strain_sum = 0.0

        for first in range(max_slots):
            amount_a = stoichiometry[idx, first]
            if amount_a <= 0.0:
                continue
            for second in range(first + 1, max_slots):
                amount_b = stoichiometry[idx, second]
                if amount_b <= 0.0:
                    continue
                pair_weight = math.sqrt(amount_a * amount_b) / total_atoms
                radius_sum = radii[idx, first] + radii[idx, second]
                size_term = math.exp(-abs(radii[idx, first] - radii[idx, second]) / max(0.35 * radius_sum, 1.0))
                delta_chi = abs(electronegativities[idx, first] - electronegativities[idx, second])
                en_term = math.exp(-((delta_chi - 1.05) * (delta_chi - 1.05)) / 0.65)
                modulus_term = math.sqrt(moduli[idx, first] * moduli[idx, second])
                bond = modulus_term * size_term * en_term
                strain = abs(radii[idx, first] - radii[idx, second]) / max(avg_radius, 1.0)
                strain += 0.24 * abs(valences[idx, first] - valences[idx, second]) / max(avg_valence, 1.0)
                pair_weight_sum += pair_weight
                bond_sum += bond * pair_weight
                strain_sum += strain * pair_weight

        pair_weight_sum = max(pair_weight_sum, 1.0e-6)
        bond_strength = bond_sum / pair_weight_sum
        chemical_strain = strain_sum / pair_weight_sum

        hydrogen_fraction = hydrogen_atoms / total_atoms
        light_fraction = light_atoms / total_atoms
        d_block_fraction = d_block_atoms / total_atoms
        rare_fraction = rare_atoms / total_atoms

        structure_code = structure_codes[idx]
        if structure_code == 0:
            packing_ideal = 0.74
            anisotropy = 1.00
            phonon_factor = 1.00
        elif structure_code == 1:
            packing_ideal = 0.69
            anisotropy = 1.08
            phonon_factor = 1.05
        elif structure_code == 2:
            packing_ideal = 0.66
            anisotropy = 0.95
            phonon_factor = 0.96
        else:
            packing_ideal = 0.74
            anisotropy = 1.12
            phonon_factor = 1.08

        packing_fraction = packing_ideal * (1.0 - 0.16 * radius_mismatch + 0.05 * d_block_fraction)
        packing_fraction = min(max(packing_fraction, 0.45), 0.82)

        avg_radius_ang = avg_radius * 0.01
        atomic_volume_ang3 = (4.0 / 3.0) * pi * max(avg_radius_ang, 0.2) ** 3
        cell_volume_ang3 = total_atoms * atomic_volume_ang3 / max(packing_fraction, 0.45)
        cell_volume_ang3 *= 1.0 + 0.14 * anisotropy + 0.08 * chemical_strain
        cell_volume_m3 = max(cell_volume_ang3, 1.0e-6) * 1.0e-30

        formula_mass_kg = (avg_mass * total_atoms) / avogadro_kg
        density_kg_m3 = formula_mass_kg / cell_volume_m3
        sound_velocity = math.sqrt(max(avg_modulus, 1.0) * 1.0e9 / max(density_kg_m3, 100.0))
        atom_density = total_atoms / cell_volume_m3
        theta_d = hbar_over_kb * ((6.0 * pi * pi * atom_density) ** (1.0 / 3.0)) * sound_velocity
        theta_d *= phonon_factor * (1.0 + 0.55 * hydrogen_fraction + 0.18 * light_fraction)
        theta_d = min(max(theta_d, 60.0), 2600.0)

        electron_density = valence_total / max(cell_volume_ang3, 1.0)
        band_factor = 1.0 + 0.30 * d_block_fraction + 0.12 * rare_fraction + 0.08 * anisotropy
        dos_fermi = 1.15 * (max(electron_density, 1.0e-6) ** (1.0 / 3.0)) * band_factor
        dos_fermi /= 1.0 + 0.18 * radius_mismatch + 0.06 * theta_d / 1000.0
        metallicity = 0.32 + 0.40 * d_block_fraction + 0.18 * rare_fraction + 0.10 * light_fraction
        metallicity += 0.18 * math.exp(-((avg_en - 2.10) * (avg_en - 2.10)) / 0.85)
        metallicity += 0.12 * math.exp(-((en_spread - 0.75) * (en_spread - 0.75)) / 0.55)
        metallicity -= 0.12 * math.exp(-((avg_en - 3.0) * (avg_en - 3.0)) / 0.25)
        metallicity = min(max(metallicity, 0.18), 1.45)
        dos_fermi *= metallicity
        insulator_penalty = math.exp(
            -2.5 * max(avg_en - 2.55, 0.0) * max(1.0 - 2.5 * (d_block_fraction + rare_fraction), 0.0)
        )
        dos_fermi *= insulator_penalty
        hydride_metallization = hydrogen_fraction * math.exp(-((avg_en - 2.10) * (avg_en - 2.10)) / 0.35)
        hydride_metallization *= 0.45 + 0.90 * d_block_fraction + 1.10 * rare_fraction + 0.20 * light_fraction
        dos_fermi *= 1.0 + 2.00 * hydride_metallization
        theta_d *= 1.0 + 0.30 * hydride_metallization

        covalency = math.exp(-((en_spread - 0.65) * (en_spread - 0.65)) / 0.22)
        softness = 1.30 / (1.0 + (theta_d / 2200.0) ** 1.3) + 0.20
        lambda_ep = 0.06 + 2.55 * dos_fermi * covalency * softness * (bond_strength / 220.0)
        lambda_ep /= math.sqrt(max(avg_mass / 6.0, 1.0e-4)) + 0.35
        lambda_ep *= 1.0 + 0.60 * hydrogen_fraction + 0.22 * light_fraction
        hydride_synergy = 1.0 + 3.20 * hydride_metallization
        lambda_ep *= hydride_synergy
        lambda_ep *= insulator_penalty
        lambda_ep *= max(0.35, 1.0 - 0.18 * radius_mismatch) * max(0.35, 1.0 - 0.15 * chemical_strain)
        lambda_ep = min(max(lambda_ep, 0.05), 4.5)

        lattice_energy = -0.018 * bond_strength * total_atoms * (0.9 + 0.3 * covalency) * (1.0 - 0.35 * chemical_strain)
        lattice_energy = min(lattice_energy, -0.1)

        packing_score = math.exp(-((packing_fraction - packing_ideal) * (packing_fraction - packing_ideal)) / 0.01)
        stability = 0.95 - 0.55 * radius_mismatch - 0.22 * abs(en_spread - 0.70) - 0.30 * chemical_strain
        stability += 0.18 * packing_score + 0.10 * covalency
        stability = min(max(stability, 0.0), 1.0)

        denominator = lambda_ep - mu_star * (1.0 + 0.62 * lambda_ep)
        if denominator <= 1.0e-6:
            tc = 0.0
        else:
            exponent = -1.04 * (1.0 + lambda_ep) / denominator
            exponent = min(max(exponent, -80.0), 80.0)
            tc = (theta_d / 1.45) * math.exp(exponent)
            tc = min(max(tc, 0.0), 5000.0)

        out_features[idx, 0] = avg_mass
        out_features[idx, 1] = avg_radius
        out_features[idx, 2] = avg_valence
        out_features[idx, 3] = avg_en
        out_features[idx, 4] = avg_modulus
        out_features[idx, 5] = electron_density
        out_features[idx, 6] = theta_d
        out_features[idx, 7] = lambda_ep
        out_features[idx, 8] = lattice_energy
        out_features[idx, 9] = stability
        out_features[idx, 10] = dos_fermi
        out_features[idx, 11] = density_kg_m3
        out_features[idx, 12] = hydrogen_fraction
        out_features[idx, 13] = light_fraction
        out_features[idx, 14] = d_block_fraction
        out_features[idx, 15] = rare_fraction
        out_features[idx, 16] = total_atoms
        out_features[idx, 17] = chemical_strain
        out_features[idx, 18] = bond_strength
        out_features[idx, 19] = packing_fraction
        out_features[idx, 20] = tc


class GPUComputeEngine:
    def __init__(self, force_cpu: bool = False) -> None:
        self.force_cpu = force_cpu
        self.cuda_enabled = bool(_NUMBA_CUDA_AVAILABLE and not force_cpu)
        self.device_name = "CPU fallback"
        if self.cuda_enabled:
            try:
                device = cuda.get_current_device()
                self.device_name = f"{device.name.decode() if isinstance(device.name, bytes) else device.name} via Numba CUDA"
            except Exception:
                self.cuda_enabled = False
                self.device_name = "CPU fallback"

    def describe(self) -> str:
        return self.device_name

    def evaluate_batch(self, batch, mu_star: float = 0.10) -> dict[str, np.ndarray]:
        if self.cuda_enabled:
            try:
                return self._evaluate_batch_gpu(batch, mu_star=mu_star)
            except Exception:
                self.cuda_enabled = False
                self.device_name = "CPU fallback (CUDA error)"
        return evaluate_materials_cpu(
            atomic_numbers=batch.atomic_numbers,
            masses=batch.masses,
            radii=batch.radii,
            valences=batch.valences,
            electronegativities=batch.electronegativities,
            moduli=batch.moduli,
            stoichiometry=batch.stoichiometry,
            structure_codes=batch.structure_codes,
            mu_star=mu_star,
        )

    def _evaluate_batch_gpu(self, batch, mu_star: float = 0.10) -> dict[str, np.ndarray]:
        rows = batch.stoichiometry.shape[0]
        out = cuda.device_array((rows, len(FEATURE_ORDER)), dtype=np.float32)
        threads_per_block = 128
        blocks_per_grid = (rows + threads_per_block - 1) // threads_per_block

        _evaluate_materials_kernel[blocks_per_grid, threads_per_block](
            cuda.to_device(np.ascontiguousarray(batch.atomic_numbers, dtype=np.int16)),
            cuda.to_device(np.ascontiguousarray(batch.masses, dtype=np.float32)),
            cuda.to_device(np.ascontiguousarray(batch.radii, dtype=np.float32)),
            cuda.to_device(np.ascontiguousarray(batch.valences, dtype=np.float32)),
            cuda.to_device(np.ascontiguousarray(batch.electronegativities, dtype=np.float32)),
            cuda.to_device(np.ascontiguousarray(batch.moduli, dtype=np.float32)),
            cuda.to_device(np.ascontiguousarray(batch.stoichiometry, dtype=np.float32)),
            cuda.to_device(np.ascontiguousarray(batch.structure_codes, dtype=np.int8)),
            np.float32(mu_star),
            out,
        )
        matrix = out.copy_to_host()
        return {name: matrix[:, index] for index, name in enumerate(FEATURE_ORDER)}

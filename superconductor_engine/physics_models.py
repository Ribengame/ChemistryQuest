from __future__ import annotations

import math

import numpy as np

from superconductor_engine.superconductivity import compute_critical_temperature

HBAR_OVER_KB = 7.638232e-12
AVOGADRO_KG = 6.02214076e26
PI = math.pi
FEATURE_NAMES = (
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

_STRUCTURE_PACKING = np.array([0.74, 0.69, 0.66, 0.74], dtype=np.float32)
_STRUCTURE_ANISOTROPY = np.array([1.00, 1.08, 0.95, 1.12], dtype=np.float32)
_STRUCTURE_PHONON = np.array([1.00, 1.05, 0.96, 1.08], dtype=np.float32)


def _structure_factors(structure_codes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        _STRUCTURE_PACKING[structure_codes],
        _STRUCTURE_ANISOTROPY[structure_codes],
        _STRUCTURE_PHONON[structure_codes],
    )


def evaluate_materials_cpu(
    atomic_numbers: np.ndarray,
    masses: np.ndarray,
    radii: np.ndarray,
    valences: np.ndarray,
    electronegativities: np.ndarray,
    moduli: np.ndarray,
    stoichiometry: np.ndarray,
    structure_codes: np.ndarray,
    mu_star: float = 0.10,
) -> dict[str, np.ndarray]:
    """Screening-grade physics model.

    The equations use material descriptors that map back to BCS / McMillan ideas:
    low atomic mass and high stiffness lift Debye frequency, while DOS and
    chemically compatible bonds raise electron-phonon coupling.
    """

    stoich = stoichiometry.astype(np.float32)
    atom_count = np.sum(stoich, axis=1)
    weights = np.divide(stoich, atom_count[:, None], out=np.zeros_like(stoich), where=atom_count[:, None] > 0.0)

    avg_mass = np.sum(masses * weights, axis=1)
    avg_radius = np.sum(radii * weights, axis=1)
    avg_valence = np.sum(valences * weights, axis=1)
    avg_en = np.sum(electronegativities * weights, axis=1)
    avg_modulus = np.sum(moduli * weights, axis=1)

    radius_mismatch = np.sqrt(np.sum(((radii - avg_radius[:, None]) ** 2) * weights, axis=1)) / np.maximum(avg_radius, 1.0)
    en_spread = np.sqrt(
        np.sum(((electronegativities - avg_en[:, None]) ** 2) * weights, axis=1)
    )

    pair_weight_sum = np.zeros_like(atom_count)
    bond_sum = np.zeros_like(atom_count)
    strain_sum = np.zeros_like(atom_count)
    max_slots = stoich.shape[1]

    for i in range(max_slots):
        for j in range(i + 1, max_slots):
            valid = (stoich[:, i] > 0.0) & (stoich[:, j] > 0.0)
            if not np.any(valid):
                continue

            pair_weight = np.sqrt(stoich[:, i] * stoich[:, j]) / np.maximum(atom_count, 1.0)
            size_term = np.exp(
                -np.abs(radii[:, i] - radii[:, j]) / np.maximum(0.35 * (radii[:, i] + radii[:, j]), 1.0)
            )
            delta_chi = np.abs(electronegativities[:, i] - electronegativities[:, j])
            en_term = np.exp(-((delta_chi - 1.05) ** 2) / 0.65)
            modulus_term = np.sqrt(moduli[:, i] * moduli[:, j])
            bond = modulus_term * size_term * en_term
            strain = (
                np.abs(radii[:, i] - radii[:, j]) / np.maximum(avg_radius, 1.0)
                + 0.24 * np.abs(valences[:, i] - valences[:, j]) / np.maximum(avg_valence, 1.0)
            )

            pair_weight_sum += pair_weight * valid
            bond_sum += bond * pair_weight * valid
            strain_sum += strain * pair_weight * valid

    pair_weight_sum = np.maximum(pair_weight_sum, 1.0e-6)
    bond_strength = bond_sum / pair_weight_sum
    chemical_strain = strain_sum / pair_weight_sum

    hydrogen_fraction = np.sum(stoich * (atomic_numbers == 1), axis=1) / np.maximum(atom_count, 1.0)
    light_fraction = np.sum(stoich * (atomic_numbers <= 8), axis=1) / np.maximum(atom_count, 1.0)
    d_block_mask = (
        ((atomic_numbers >= 21) & (atomic_numbers <= 30))
        | ((atomic_numbers >= 39) & (atomic_numbers <= 48))
        | ((atomic_numbers >= 72) & (atomic_numbers <= 80))
    )
    d_block_fraction = np.sum(stoich * d_block_mask, axis=1) / np.maximum(atom_count, 1.0)
    rare_earth_fraction = np.sum(stoich * ((atomic_numbers >= 57) & (atomic_numbers <= 71)), axis=1) / np.maximum(
        atom_count, 1.0
    )

    packing_ideal, anisotropy, phonon_factor = _structure_factors(structure_codes)
    packing_fraction = np.clip(packing_ideal * (1.0 - 0.16 * radius_mismatch + 0.05 * d_block_fraction), 0.45, 0.82)

    avg_radius_ang = avg_radius * 0.01
    atomic_volume_ang3 = (4.0 / 3.0) * PI * np.maximum(avg_radius_ang, 0.2) ** 3
    cell_volume_ang3 = atom_count * atomic_volume_ang3 / np.maximum(packing_fraction, 0.45)
    cell_volume_ang3 *= 1.0 + 0.14 * anisotropy + 0.08 * chemical_strain
    cell_volume_m3 = np.maximum(cell_volume_ang3, 1.0e-6) * 1.0e-30

    formula_mass_kg = (avg_mass * atom_count) / AVOGADRO_KG
    density_kg_m3 = formula_mass_kg / cell_volume_m3
    sound_velocity = np.sqrt(np.maximum(avg_modulus, 1.0) * 1.0e9 / np.maximum(density_kg_m3, 100.0))
    atom_density = atom_count / cell_volume_m3

    # Debye temperature follows the usual acoustic-phonon scaling:
    # higher sound velocity and denser atomic packing raise the phonon cutoff.
    theta_d = HBAR_OVER_KB * np.cbrt(6.0 * PI * PI * atom_density) * sound_velocity
    theta_d *= phonon_factor * (1.0 + 0.55 * hydrogen_fraction + 0.18 * light_fraction)
    theta_d = np.clip(theta_d, 60.0, 2600.0)

    valence_total = np.sum(valences * stoich, axis=1)
    electron_density = valence_total / np.maximum(cell_volume_ang3, 1.0)
    band_factor = 1.0 + 0.30 * d_block_fraction + 0.12 * rare_earth_fraction + 0.08 * anisotropy
    dos_fermi = 1.15 * np.cbrt(np.maximum(electron_density, 1.0e-6)) * band_factor
    dos_fermi /= 1.0 + 0.18 * radius_mismatch + 0.06 * theta_d / 1000.0
    # Metallic screening proxy suppresses obviously molecular / insulating
    # compositions and favors electronically connected frameworks.
    metallicity = 0.32 + 0.40 * d_block_fraction + 0.18 * rare_earth_fraction + 0.10 * light_fraction
    metallicity += 0.18 * np.exp(-((avg_en - 2.10) ** 2) / 0.85)
    metallicity += 0.12 * np.exp(-((en_spread - 0.75) ** 2) / 0.55)
    metallicity -= 0.12 * np.exp(-((avg_en - 3.0) ** 2) / 0.25)
    metallicity = np.clip(metallicity, 0.18, 1.45)
    dos_fermi *= metallicity
    insulator_penalty = np.exp(
        -2.5 * np.maximum(avg_en - 2.55, 0.0) * np.maximum(1.0 - 2.5 * (d_block_fraction + rare_earth_fraction), 0.0)
    )
    dos_fermi *= insulator_penalty
    hydride_metallization = hydrogen_fraction * np.exp(-((avg_en - 2.10) ** 2) / 0.35)
    hydride_metallization *= 0.45 + 0.90 * d_block_fraction + 1.10 * rare_earth_fraction + 0.20 * light_fraction
    dos_fermi *= 1.0 + 2.00 * hydride_metallization
    theta_d *= 1.0 + 0.30 * hydride_metallization

    # In McMillan theory lambda grows with DOS(E_F) and bond matrix elements,
    # but drops with phonon hardening and large ionic mass.
    covalency = np.exp(-((en_spread - 0.65) ** 2) / 0.22)
    softness = 1.30 / (1.0 + (theta_d / 2200.0) ** 1.3) + 0.20
    lambda_ep = 0.06 + 2.55 * dos_fermi * covalency * softness * (bond_strength / 220.0)
    lambda_ep /= np.sqrt(np.maximum(avg_mass / 6.0, 1.0e-4)) + 0.35
    lambda_ep *= 1.0 + 0.60 * hydrogen_fraction + 0.22 * light_fraction
    hydride_synergy = 1.0 + 3.20 * hydride_metallization
    lambda_ep *= hydride_synergy
    lambda_ep *= insulator_penalty
    lambda_ep *= np.maximum(0.35, 1.0 - 0.18 * radius_mismatch) * np.maximum(0.35, 1.0 - 0.15 * chemical_strain)
    lambda_ep = np.clip(lambda_ep, 0.05, 4.5)

    lattice_energy = -0.018 * bond_strength * atom_count * (0.9 + 0.3 * covalency) * (1.0 - 0.35 * chemical_strain)
    lattice_energy = np.minimum(lattice_energy, -0.1)

    # Structural stability is a screening score, not a full free-energy calculation.
    packing_score = np.exp(-((packing_fraction - packing_ideal) ** 2) / 0.01)
    stability = 0.95 - 0.55 * radius_mismatch - 0.22 * np.abs(en_spread - 0.70) - 0.30 * chemical_strain
    stability += 0.18 * packing_score + 0.10 * covalency
    stability = np.clip(stability, 0.0, 1.0)

    tc = compute_critical_temperature(theta_d, lambda_ep, mu_star=mu_star).astype(np.float32)

    return {
        "avg_mass_amu": avg_mass.astype(np.float32),
        "avg_radius_pm": avg_radius.astype(np.float32),
        "avg_valence": avg_valence.astype(np.float32),
        "avg_electronegativity": avg_en.astype(np.float32),
        "avg_modulus_gpa": avg_modulus.astype(np.float32),
        "electron_density_a3": electron_density.astype(np.float32),
        "theta_D_K": theta_d.astype(np.float32),
        "lambda_ep": lambda_ep.astype(np.float32),
        "lattice_energy_eV": lattice_energy.astype(np.float32),
        "stability_score": stability.astype(np.float32),
        "dos_fermi": dos_fermi.astype(np.float32),
        "density_kg_m3": density_kg_m3.astype(np.float32),
        "hydrogen_fraction": hydrogen_fraction.astype(np.float32),
        "light_fraction": light_fraction.astype(np.float32),
        "d_block_fraction": d_block_fraction.astype(np.float32),
        "rare_earth_fraction": rare_earth_fraction.astype(np.float32),
        "atom_count": atom_count.astype(np.float32),
        "chemical_strain": chemical_strain.astype(np.float32),
        "bond_strength": bond_strength.astype(np.float32),
        "packing_fraction": packing_fraction.astype(np.float32),
        "critical_temperature_K": tc.astype(np.float32),
    }

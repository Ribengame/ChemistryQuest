from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class ElementRecord:
    symbol: str
    atomic_number: int
    atomic_mass: float
    atomic_radius_pm: float
    valence_electrons: int
    electronegativity: float
    elastic_modulus_gpa: float


_ELEMENT_ROWS = (
    ElementRecord("H", 1, 1.008, 53.0, 1, 2.20, 120.0),
    ElementRecord("Li", 3, 6.94, 167.0, 1, 0.98, 11.0),
    ElementRecord("Be", 4, 9.012, 112.0, 2, 1.57, 287.0),
    ElementRecord("B", 5, 10.81, 87.0, 3, 2.04, 380.0),
    ElementRecord("C", 6, 12.011, 67.0, 4, 2.55, 1050.0),
    ElementRecord("N", 7, 14.007, 56.0, 5, 3.04, 220.0),
    ElementRecord("O", 8, 15.999, 48.0, 6, 3.44, 210.0),
    ElementRecord("Na", 11, 22.990, 190.0, 1, 0.93, 10.0),
    ElementRecord("Mg", 12, 24.305, 145.0, 2, 1.31, 45.0),
    ElementRecord("Al", 13, 26.982, 118.0, 3, 1.61, 70.0),
    ElementRecord("Si", 14, 28.085, 111.0, 4, 1.90, 150.0),
    ElementRecord("P", 15, 30.974, 98.0, 5, 2.19, 34.0),
    ElementRecord("S", 16, 32.06, 88.0, 6, 2.58, 70.0),
    ElementRecord("K", 19, 39.098, 243.0, 1, 0.82, 3.5),
    ElementRecord("Ca", 20, 40.078, 194.0, 2, 1.00, 20.0),
    ElementRecord("Sc", 21, 44.956, 184.0, 3, 1.36, 74.0),
    ElementRecord("Ti", 22, 47.867, 176.0, 4, 1.54, 116.0),
    ElementRecord("V", 23, 50.942, 171.0, 5, 1.63, 128.0),
    ElementRecord("Cr", 24, 51.996, 166.0, 6, 1.66, 279.0),
    ElementRecord("Mn", 25, 54.938, 161.0, 7, 1.55, 198.0),
    ElementRecord("Fe", 26, 55.845, 156.0, 8, 1.83, 211.0),
    ElementRecord("Co", 27, 58.933, 152.0, 9, 1.88, 209.0),
    ElementRecord("Ni", 28, 58.693, 149.0, 10, 1.91, 200.0),
    ElementRecord("Cu", 29, 63.546, 145.0, 11, 1.90, 130.0),
    ElementRecord("Zn", 30, 65.38, 142.0, 12, 1.65, 108.0),
    ElementRecord("Ga", 31, 69.723, 136.0, 3, 1.81, 10.0),
    ElementRecord("Ge", 32, 72.630, 125.0, 4, 2.01, 103.0),
    ElementRecord("As", 33, 74.922, 114.0, 5, 2.18, 22.0),
    ElementRecord("Se", 34, 78.971, 103.0, 6, 2.55, 18.0),
    ElementRecord("Sr", 38, 87.62, 219.0, 2, 0.95, 15.0),
    ElementRecord("Y", 39, 88.906, 212.0, 3, 1.22, 64.0),
    ElementRecord("Zr", 40, 91.224, 206.0, 4, 1.33, 88.0),
    ElementRecord("Nb", 41, 92.906, 198.0, 5, 1.60, 105.0),
    ElementRecord("Mo", 42, 95.95, 190.0, 6, 2.16, 329.0),
    ElementRecord("Pd", 46, 106.42, 169.0, 10, 2.20, 121.0),
    ElementRecord("Ag", 47, 107.868, 165.0, 11, 1.93, 83.0),
    ElementRecord("Cd", 48, 112.414, 161.0, 12, 1.69, 50.0),
    ElementRecord("In", 49, 114.818, 156.0, 3, 1.78, 11.0),
    ElementRecord("Sn", 50, 118.710, 145.0, 4, 1.96, 50.0),
    ElementRecord("Sb", 51, 121.760, 133.0, 5, 2.05, 42.0),
    ElementRecord("Te", 52, 127.60, 123.0, 6, 2.10, 43.0),
    ElementRecord("Ba", 56, 137.327, 253.0, 2, 0.89, 13.0),
    ElementRecord("La", 57, 138.905, 195.0, 3, 1.10, 37.0),
    ElementRecord("Ce", 58, 140.116, 185.0, 4, 1.12, 34.0),
    ElementRecord("Pr", 59, 140.908, 247.0, 3, 1.13, 33.0),
    ElementRecord("Nd", 60, 144.242, 206.0, 3, 1.14, 41.0),
    ElementRecord("Sm", 62, 150.36, 238.0, 3, 1.17, 46.0),
    ElementRecord("Eu", 63, 151.964, 231.0, 2, 1.20, 18.0),
    ElementRecord("Gd", 64, 157.25, 233.0, 3, 1.20, 55.0),
    ElementRecord("Dy", 66, 162.500, 228.0, 3, 1.22, 61.0),
    ElementRecord("Er", 68, 167.259, 226.0, 3, 1.24, 69.0),
    ElementRecord("Yb", 70, 173.045, 222.0, 2, 1.10, 24.0),
    ElementRecord("Hf", 72, 178.49, 208.0, 4, 1.30, 78.0),
    ElementRecord("Ta", 73, 180.948, 200.0, 5, 1.50, 186.0),
    ElementRecord("W", 74, 183.84, 193.0, 6, 2.36, 411.0),
    ElementRecord("Re", 75, 186.207, 188.0, 7, 1.90, 463.0),
    ElementRecord("Os", 76, 190.23, 185.0, 8, 2.20, 550.0),
    ElementRecord("Ir", 77, 192.217, 180.0, 9, 2.20, 528.0),
    ElementRecord("Pt", 78, 195.084, 177.0, 10, 2.28, 168.0),
    ElementRecord("Au", 79, 196.967, 174.0, 11, 2.54, 79.0),
    ElementRecord("Hg", 80, 200.592, 171.0, 12, 2.00, 25.0),
    ElementRecord("Pb", 82, 207.2, 175.0, 4, 2.33, 16.0),
    ElementRecord("Bi", 83, 208.980, 160.0, 5, 2.02, 32.0),
)

ELEMENTS = {row.symbol: row for row in _ELEMENT_ROWS}

DEFAULT_SEARCH_SYMBOLS = tuple(row.symbol for row in _ELEMENT_ROWS)


def get_element_records(symbols: Iterable[str] | None = None) -> list[ElementRecord]:
    if symbols is None:
        return list(_ELEMENT_ROWS)
    return [ELEMENTS[symbol] for symbol in symbols]


def build_element_table(symbols: Iterable[str] | None = None) -> dict[str, np.ndarray]:
    rows = get_element_records(symbols)
    return {
        "symbols": np.array([row.symbol for row in rows], dtype="U3"),
        "atomic_numbers": np.array([row.atomic_number for row in rows], dtype=np.int16),
        "atomic_masses": np.array([row.atomic_mass for row in rows], dtype=np.float32),
        "atomic_radii_pm": np.array([row.atomic_radius_pm for row in rows], dtype=np.float32),
        "valence_electrons": np.array([row.valence_electrons for row in rows], dtype=np.float32),
        "electronegativities": np.array([row.electronegativity for row in rows], dtype=np.float32),
        "elastic_moduli_gpa": np.array([row.elastic_modulus_gpa for row in rows], dtype=np.float32),
    }


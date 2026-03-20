from __future__ import annotations


def _candidate_key(candidate: dict[str, float]) -> tuple[float, ...]:
    return (
        float(candidate["critical_temperature_K"]),
        float(candidate["stability_score"]),
        -float(candidate["lattice_energy_eV"]),
        float(candidate["lambda_ep"]),
        float(candidate["theta_D_K"]),
    )


def rank_candidates(candidates: list[dict[str, float]], limit: int = 25) -> list[dict[str, float]]:
    return sorted(candidates, key=_candidate_key, reverse=True)[:limit]


def merge_ranked_candidates(
    current: list[dict[str, float]],
    new_candidates: list[dict[str, float]],
    limit: int = 25,
) -> list[dict[str, float]]:
    return rank_candidates(current + new_candidates, limit=limit)


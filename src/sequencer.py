"""Módulo 3: Algoritmo de Secuenciación de Playlist por Grafo Camelot y BPM."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.config import BEATMATCH_TOLERANCE
from src.db import TrackMetadata

MAX_BPM_DIFF_RATIO: float = BEATMATCH_TOLERANCE


@dataclass(frozen=True, slots=True)
class TransitionEdge:
    """Arista ponderada entre dos pistas en el grafo de secuenciación."""

    from_track_id: int | None
    to_track_id: int | None
    cost: float
    bpm_diff_ratio: float
    bpm_within_limit: bool
    camelot_distance: float
    harmonic_compatible: bool


@dataclass(frozen=True, slots=True)
class SequencedStep:
    """Paso ordenado de la playlist con métricas respecto a la pista anterior."""

    position: int
    track: TrackMetadata
    incoming_edge: TransitionEdge | None = None


def parse_camelot(code: str) -> tuple[int, str]:
    """Convierte un código Camelot (ej. '8A', '12B') en `(número, letra)`."""
    cleaned = code.strip().upper()
    if len(cleaned) < 2 or cleaned[-1] not in {"A", "B"}:
        raise ValueError(f"Código Camelot inválido: {code!r}")
    num = int(cleaned[:-1])
    if not 1 <= num <= 12:
        raise ValueError(f"Número Camelot fuera de rango (1-12): {code!r}")
    return num, cleaned[-1]


def circular_wheel_distance(num_a: int, num_b: int) -> int:
    """Distancia circular mínima en la rueda de 12 horas."""
    diff = abs(num_a - num_b)
    return min(diff, 12 - diff)


def camelot_distance(code_a: str, code_b: str) -> tuple[float, bool]:
    """Calcula distancia armónica Camelot y si es compatible para mezcla directa."""
    num_a, letter_a = parse_camelot(code_a)
    num_b, letter_b = parse_camelot(code_b)

    wheel_dist = circular_wheel_distance(num_a, num_b)
    if num_a == num_b and letter_a == letter_b:
        return 0.0, True
    if num_a == num_b and letter_a != letter_b:
        return 0.5, True
    if wheel_dist == 1 and letter_a == letter_b:
        return 1.0, True

    # Penalización creciente para saltos armónicos no adyacentes
    letter_penalty = 0.75 if letter_a != letter_b else 0.0
    return float(1.5 + wheel_dist + letter_penalty), False


def bpm_transition_cost(
    bpm_a: float,
    bpm_b: float,
    max_diff_ratio: float = MAX_BPM_DIFF_RATIO,
) -> tuple[float, float, bool]:
    """Evalúa el salto relativo de BPM y aplica penalización fuerte si supera ±6%."""
    if bpm_a <= 0.0 or bpm_b <= 0.0:
        return 100.0, 1.0, False

    diff_ratio = min(
        abs(candidate - bpm_a) / bpm_a
        for candidate in (bpm_b, bpm_b * 2.0, bpm_b * 0.5)
    )
    within_limit = diff_ratio <= max_diff_ratio
    if within_limit:
        cost = (diff_ratio / max_diff_ratio) * 2.0
    else:
        excess = diff_ratio - max_diff_ratio
        cost = 25.0 + (excess * 200.0)
    return round(cost, 6), round(diff_ratio, 6), within_limit


def compute_energy_level(rms_energy: float) -> int:
    """Mapea la energía RMS promedio a la escala DJ de intensidad del 1 al 10."""
    if rms_energy <= 0.0:
        return 1
    # Rango típico RMS en música masterizada: 0.03 (suave) -> 0.30 (peak time)
    scaled = 1.0 + ((rms_energy - 0.03) / 0.27) * 9.0
    return int(max(1, min(10, round(scaled))))


def evaluate_transition(track_a: TrackMetadata, track_b: TrackMetadata) -> TransitionEdge:
    """Calcula el peso de transición entre `track_a` -> `track_b` en el grafo."""
    cam_dist, harmonic_ok = camelot_distance(track_a.camelot_code, track_b.camelot_code)
    bpm_cost, bpm_ratio, bpm_ok = bpm_transition_cost(track_a.bpm, track_b.bpm)
    energy_a = compute_energy_level(track_a.rms_energy)
    energy_b = compute_energy_level(track_b.rms_energy)
    energy_step = abs(energy_b - energy_a)
    energy_penalty = energy_step * 0.4 + (3.0 if energy_step > 3 else 0.0)

    harmonic_weight = cam_dist * 3.0 if harmonic_ok else (12.0 + cam_dist * 4.0)
    total_cost = round(harmonic_weight + bpm_cost + energy_penalty, 6)

    return TransitionEdge(
        from_track_id=track_a.id,
        to_track_id=track_b.id,
        cost=total_cost,
        bpm_diff_ratio=bpm_ratio,
        bpm_within_limit=bpm_ok,
        camelot_distance=cam_dist,
        harmonic_compatible=harmonic_ok,
    )


def _cost_matrix(edge_matrix: list[list[TransitionEdge | None]]) -> np.ndarray:
    """Costes de las aristas en una matriz `(n, n)`; la diagonal no se usa."""
    n = len(edge_matrix)
    costs = np.full((n, n), np.inf, dtype=np.float64)
    for i, row in enumerate(edge_matrix):
        for j, edge in enumerate(row):
            if edge is not None:
                costs[i, j] = edge.cost
    return costs


def _greedy_path_from_start(start_idx: int, costs: np.ndarray) -> tuple[list[int], float]:
    """Construye un camino por vecino más cercano desde `start_idx`."""
    n = costs.shape[0]
    visited = np.zeros(n, dtype=bool)
    visited[start_idx] = True
    order = [start_idx]
    total_cost = 0.0
    current = start_idx
    for _ in range(n - 1):
        row = np.where(visited, np.inf, costs[current])
        best_next = int(np.argmin(row))
        total_cost += float(row[best_next])
        visited[best_next] = True
        order.append(best_next)
        current = best_next
    return order, total_cost


def _path_cost(order: list[int], costs: np.ndarray) -> float:
    idx = np.asarray(order, dtype=np.intp)
    if idx.size < 2:
        return 0.0
    return float(costs[idx[:-1], idx[1:]].sum())


def _refine_two_opt(
    order: list[int],
    costs: np.ndarray,
    lock_start: bool = False,
) -> list[int]:
    """Refinamiento local 2-opt para reducir el coste total del camino abierto.

    Invertir el tramo `[i, j]` cambia las dos aristas de sus bordes y el sentido
    de todas las de dentro (los costes no son del todo simétricos). Con sumas
    prefijas de los costes en ambos sentidos, la mejora de todas las inversiones
    `(i, j)` sale en una sola matriz de numpy; en cada pasada se aplica la mejor,
    hasta que ninguna mejore.
    """
    n = len(order)
    # Con costes asimétricos, invertir ayuda incluso con 2 o 3 pistas.
    if n < 2:
        return list(order)

    best = np.asarray(order, dtype=np.int64)
    rows = np.arange(n)[:, None]
    cols = np.arange(n)[None, :]
    start_i = 1 if lock_start else 0
    valid = (cols > rows) & (rows >= start_i)
    while True:
        ordered = costs[np.ix_(best, best)]  # ordered[a, b] = coste de best[a] -> best[b]
        fwd = np.diagonal(ordered, offset=1)
        rev = np.diagonal(ordered, offset=-1)
        pf = np.concatenate([[0.0], np.cumsum(fwd)])
        pr = np.concatenate([[0.0], np.cumsum(rev)])
        delta = (pr[None, :] - pr[:, None]) - (pf[None, :] - pf[:, None])
        # Borde izquierdo: prev -> i pasa a prev -> j (solo si i > 0).
        delta[1:, :] += ordered[:-1, :] - fwd[:, None]
        # Borde derecho: j -> next pasa a i -> next (solo si j < n - 1).
        delta[:, :-1] += ordered[:, 1:] - fwd[None, :]
        delta = np.where(valid, delta, np.inf)
        flat = int(np.argmin(delta))
        i, j = divmod(flat, n)
        if delta[i, j] >= -1e-9:
            break
        best[i:j + 1] = best[i:j + 1][::-1].copy()
    return [int(x) for x in best]


class PlaylistSequencer:
    """Ordena pistas analizadas buscando flujo armónico Camelot y continuidad de BPM."""

    def sequence(
        self,
        tracks: list[TrackMetadata],
        start_track_id: int | None = None,
    ) -> list[SequencedStep]:
        """Retorna la secuencia óptima de pistas junto a las métricas de transición."""
        if not tracks:
            return []
        if len(tracks) == 1:
            return [SequencedStep(position=0, track=tracks[0], incoming_edge=None)]

        n = len(tracks)
        edge_matrix: list[list[TransitionEdge | None]] = [[None] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                if i != j:
                    edge_matrix[i][j] = evaluate_transition(tracks[i], tracks[j])

        if start_track_id is not None:
            start_indices = [idx for idx, t in enumerate(tracks) if t.id == start_track_id]
            if not start_indices:
                raise ValueError(f"No existe pista con id={start_track_id} en la lista.")
            candidate_starts = start_indices
            lock_start = True
        else:
            candidate_starts = list(range(n))
            lock_start = False

        best_order: list[int] = []
        best_total_cost = float("inf")
        costs = _cost_matrix(edge_matrix)

        for start_idx in candidate_starts:
            greedy_order, _ = _greedy_path_from_start(start_idx, costs)
            refined = _refine_two_opt(greedy_order, costs, lock_start=lock_start)
            cost = _path_cost(refined, costs)
            if cost < best_total_cost:
                best_total_cost = cost
                best_order = refined

        steps: list[SequencedStep] = []
        for pos, track_idx in enumerate(best_order):
            incoming = None if pos == 0 else edge_matrix[best_order[pos - 1]][track_idx]
            steps.append(
                SequencedStep(
                    position=pos,
                    track=tracks[track_idx],
                    incoming_edge=incoming,
                )
            )
        return steps

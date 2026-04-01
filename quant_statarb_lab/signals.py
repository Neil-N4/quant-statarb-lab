from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SignalState:
    position: int = 0


def next_position(
    z_score: float,
    state: SignalState,
    entry_z: float,
    exit_z: float,
    stop_z: float,
) -> SignalState:
    position = state.position
    if position == 0:
        if z_score >= entry_z:
            return SignalState(position=-1)
        if z_score <= -entry_z:
            return SignalState(position=1)
        return state
    if abs(z_score) <= exit_z or abs(z_score) >= stop_z:
        return SignalState(position=0)
    return state


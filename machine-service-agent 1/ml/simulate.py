"""Makes SIMULATED sensor readings. This is not real hospital or factory data.

Each run is one machine, with one reading per hour. Three parts can wear out.
To keep the task honest, healthy machines also have problems that look a bit like
a fault: hot rooms, new material, busy days, sudden spikes and badly set sensors.
"""
import numpy as np

from app.machines import HORIZON, WINDOW, MachineType


def _harmless(rng, hours, chance, low, high):
    """Something outside the machine changes for some hours. It is not a fault."""
    line = np.zeros(hours)
    if rng.random() < chance:
        start, size = rng.integers(0, hours), rng.integers(12, 60)
        line[start:start + size] = rng.uniform(low, high)
    return line


def _ct(rng, hours, load, wear):
    n, room = lambda s: rng.normal(0, s, hours), _harmless(rng, hours, 0.45, 2, 6)
    pump, bearing, filt = wear["cooling_pump"], wear["tube_bearing"], wear["air_filter"]
    return [21 + 0.09 * load + 0.8 * room + 7 * pump + 5 * filt + 1.2 * bearing + rng.normal(0, 0.7) + n(0.6),
            rng.normal(12, 0.5) - 3.6 * pump + n(0.35),
            rng.normal(1.6, 0.2) + 0.006 * load + 1.5 * bearing + 0.2 * pump + np.abs(n(0.22)),
            rng.normal(2400, 60) + 4 * load + 45 * room + 620 * filt + n(60)]


def _mould(rng, hours, load, wear):
    n, material = lambda s: rng.normal(0, s, hours), _harmless(rng, hours, 0.45, -1, 1)
    heater, pump, screw = wear["heater_band"], wear["hydraulic_pump"], wear["screw_wear"]
    return [rng.normal(225, 2) + 0.03 * load - 22 * heater + 2 * material + n(2.2),
            rng.normal(142, 2) - 22 * pump + 3.5 * material + n(2.4),
            rng.normal(58, 1.5) + 0.12 * load + 9 * pump + 8 * screw + 3.5 * material + 2 * heater + n(1.8),
            rng.normal(42, 0.8) - 0.01 * load + 3 * heater + 1.5 * pump + 8.5 * screw + 0.8 * material + n(0.9)]


MAKERS = {"ct": _ct, "mould": _mould}


def simulate_run(rng: np.random.Generator, machine: MachineType, fault: str):
    """Returns (readings [hours, 5 sensors], hour of failure or None)."""
    hours = int(rng.integers(200, 320))
    t = np.arange(hours)
    clock = (t + rng.integers(24)) % 24
    busy = np.where((clock >= 8) & (clock <= 19), rng.uniform(45, 75), rng.uniform(5, 20))
    load = np.clip(busy + rng.normal(0, 10, hours), 0, 100)
    wear = {name: np.zeros(hours) for name in machine.faults}
    fail_at = None
    if fault != "healthy":
        fail_at, length = hours, rng.uniform(50, 160)       # how many hours the wear takes
        line = np.clip((t - (hours - length)) / length, 0, 1) ** rng.uniform(1.2, 2.6)
        wear[fault] = line * rng.uniform(0.55, 1.2)         # some faults show only weak signs
    data = np.stack([*MAKERS[machine.key](rng, hours, load, wear), load], axis=1)
    spikes = rng.random(data.shape) < 0.004                 # harmless: single wrong readings
    data[spikes] *= rng.uniform(0.75, 1.35, spikes.sum())
    return data.astype(np.float32), fail_at


def make_runs(seed: int, count: int, machine: MachineType):
    rng = np.random.default_rng(seed)
    runs = []
    for _ in range(count):
        fault = str(rng.choice(machine.classes, p=[0.4, 0.2, 0.2, 0.2]))
        runs.append((*simulate_run(rng, machine, fault), fault))
    return runs


def make_windows(runs, machine: MachineType, step: int = 6):
    """Cut runs into 48-hour windows. Label = fault if it fails within 48 hours, else healthy."""
    x, y, run_id = [], [], []
    for i, (data, fail_at, fault) in enumerate(runs):
        for end in range(WINDOW, len(data) + 1, step):
            soon = fail_at is not None and fail_at - end < HORIZON
            x.append(data[end - WINDOW:end])
            y.append(machine.classes.index(fault) if soon else 0)
            run_id.append(i)
    return np.stack(x), np.array(y), np.array(run_id)


def demo_fleet(machine: MachineType) -> dict[str, np.ndarray]:
    """Demo machines for the web page. In a real system this would read live sensors."""
    rng, fleet = np.random.default_rng(2026), {}
    for i, (fault, hours_left) in enumerate(machine.fleet, start=1):
        data, _ = simulate_run(rng, machine, fault)
        fleet[f"{machine.prefix}-{i:02d}"] = data[:len(data) - hours_left]
    return fleet

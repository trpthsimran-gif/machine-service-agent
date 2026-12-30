"""Runs the trained models, one per machine type. Uses small ONNX files, so PyTorch is not needed."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort

from app.machines import WINDOW, MachineType

FOLDER = Path(__file__).parent.parent / "model"


@lru_cache
def metrics(key: str) -> dict:
    return json.loads((FOLDER / key / "metrics.json").read_text("utf-8"))


@lru_cache
def _session(key: str):
    return ort.InferenceSession(str(FOLDER / key / "failure_net.onnx"), providers=["CPUExecutionProvider"])


def probabilities(key: str, windows: np.ndarray) -> np.ndarray:
    scores = _session(key).run(None, {"readings": windows.astype(np.float32)})[0]
    e = np.exp(scores - scores.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def check(machine: MachineType, readings: np.ndarray) -> dict:
    """Look at the machine now and 6 hours ago. ALARM needs both to agree; one alone is WATCH."""
    if readings.ndim != 2 or readings.shape[1] != len(machine.sensors) or len(readings) < WINDOW + 6:
        raise ValueError(f"Need at least {WINDOW + 6} hours of {len(machine.sensors)} sensors.")
    if not np.isfinite(readings).all():
        raise ValueError("Some readings are missing.")
    prob = probabilities(machine.key, np.stack([readings[-WINDOW:], readings[-WINDOW - 6:-6]]))
    risk = 1 - prob[:, 0]
    over = risk >= metrics(machine.key)["alarm_limit"]
    status = "ALARM" if over.all() else "WATCH" if over.any() else "OK"
    fault = machine.classes[int(prob[0, 1:].argmax()) + 1]
    return {"status": status, "risk": round(float(risk[0]), 3), "fault": fault if status == "ALARM" else None}


def changes(machine: MachineType, readings: np.ndarray) -> list[dict]:
    """Compare the last 12 hours with this machine's own first 48 hours. Plain maths, no AI."""
    before, now = readings[:48], readings[-12:].mean(0)
    rows = []
    for i, (_, name, unit) in enumerate(machine.sensors[:-1]):  # workload is not a sign of a fault
        normal, spread = before[:, i].mean(), before[:, i].std() + 1e-6
        if abs(now[i] - normal) / spread > 1.5:
            rows.append({"name": name, "unit": unit, "normal": round(float(normal), 1),
                         "now": round(float(now[i]), 1), "direction": "up" if now[i] > normal else "down"})
    return rows

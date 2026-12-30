"""Trains one model per machine type and gives each an exam on machines it has never seen.

Run from the project folder:   python -m ml.train
"""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from app.machines import TYPES, WINDOW, MachineType
from ml.simulate import make_runs, make_windows

OUT = Path("model")


class FailureNet(nn.Module):
    """A small 1D convolution network. It slides over time and looks for patterns."""

    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean))
        self.register_buffer("std", torch.tensor(std))
        self.layers = nn.Sequential(
            nn.Conv1d(5, 32, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Flatten(), nn.Dropout(0.3), nn.Linear(64 * (WINDOW // 4), 64), nn.ReLU(),
            nn.Linear(64, 4))

    def forward(self, x):  # x: [machines, hours, sensors]
        return self.layers(((x - self.mean) / self.std).transpose(1, 2))


def alarm_scores(truth, alarm) -> dict:
    """precision: of all alarms, how many were right. recall: of all failures, how many we caught."""
    hit = int((alarm & truth).sum())
    p, r = hit / max(int(alarm.sum()), 1), hit / max(int(truth.sum()), 1)
    return {"precision": round(p, 3), "recall": round(r, 3),
            "f1": round(2 * p * r / max(p + r, 1e-9), 3)}


def pick_threshold(score, truth) -> float:
    options = np.quantile(score, np.linspace(0.3, 0.995, 200))
    return float(max(options, key=lambda t: alarm_scores(truth, score >= t)["f1"]))


def simple_rule(x, mean, std) -> np.ndarray:
    """The old way, to compare with: alarm when any one sensor's average goes far from normal."""
    return np.abs((x[:, -12:, :4].mean(1) - mean[:4]) / std[:4]).max(1)


def machine_scores(alarm, y, run_id, runs) -> dict:
    """The same question per machine, because an engineer thinks in machines, not windows.

    A failure is caught only when the alarm comes in the last 96 hours. An earlier alarm is luck
    or a mistake, so it counts as too early. Two checks in a row must agree, so one spike is not enough.
    """
    caught = missed = false_alarm = quiet = too_early = 0
    lead = []
    for i, (data, fail_at, _) in enumerate(runs):
        mine = np.where(run_id == i)[0]
        ends = WINDOW + 6 * np.arange(len(mine))
        both = alarm[mine] & np.r_[False, alarm[mine][:-1]]
        if fail_at is None:
            false_alarm += bool(both.any())
            quiet += not both.any()
            continue
        in_time = both & (fail_at - ends <= 96)
        too_early += bool((both & ~in_time).any())
        if in_time.any():
            caught += 1
            lead.append(int(fail_at - ends[np.argmax(in_time)]))
        else:
            missed += 1
    return {"failing_machines": caught + missed, "caught": caught,
            "healthy_machines": false_alarm + quiet, "false_alarms": false_alarm, "too_early": too_early,
            "median_warning_hours": int(np.median(lead)) if lead else 0}


def train(machine: MachineType):
    print(f"=== {machine.name}")
    torch.manual_seed(7)
    # Different seeds = different machines, so the test machines are never seen in training.
    learn, valid, test = (make_runs(seed, n, machine) for seed, n in ((1, 700), (2, 200), (3, 200)))
    (x, y, _), (xv, yv, _), (xt, yt, run_t) = (make_windows(runs, machine) for runs in (learn, valid, test))
    mean, std = x.mean((0, 1)), x.std((0, 1))

    net = FailureNet(mean, std)
    weight = torch.tensor(np.sqrt(len(y) / np.bincount(y, minlength=4)), dtype=torch.float32)
    loss_fn, opt = nn.CrossEntropyLoss(weight=weight), torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
    x_, y_ = torch.tensor(x), torch.tensor(y)

    def probabilities(data):
        net.eval()
        with torch.no_grad():
            return net(torch.tensor(data)).softmax(1).numpy()

    best, best_state = 0.0, None
    for epoch in range(1, 13):
        net.train()
        for batch in torch.randperm(len(x_)).split(256):
            opt.zero_grad()
            loss_fn(net(x_[batch]), y_[batch]).backward()
            opt.step()
        risk = 1 - probabilities(xv)[:, 0]
        f1 = alarm_scores(yv > 0, risk >= pick_threshold(risk, yv > 0))["f1"]
        print(f"round {epoch:2d}  validation f1 {f1:.3f}")
        if f1 > best:
            best, best_state = f1, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)

    # The alarm limit is chosen on the validation machines. The test machines are used only once, here.
    risk_v = 1 - probabilities(xv)[:, 0]
    limit = pick_threshold(risk_v, yv > 0)
    prob = probabilities(xt)
    alarm = 1 - prob[:, 0] >= limit
    right_part = prob[:, 1:].argmax(1) + 1 == yt
    rule_limit = pick_threshold(simple_rule(xv, mean, std), yv > 0)
    rule_alarm = simple_rule(xt, mean, std) >= rule_limit

    metrics = {
        "data": f"SIMULATED {machine.name}, not real data",
        "test_machines": len(test), "test_windows": len(yt), "alarm_limit": round(limit, 4),
        "model": {**alarm_scores(yt > 0, alarm), **machine_scores(alarm, yt, run_t, test),
                  "right_part": round(float(right_part[alarm & (yt > 0)].mean()), 3)},
        "simple_rule": {**alarm_scores(yt > 0, rule_alarm), **machine_scores(rule_alarm, yt, run_t, test)},
    }
    out = OUT / machine.key
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    net.eval()
    # ONNX = a small file that runs without PyTorch, so the web app stays light.
    torch.onnx.export(net, (torch.tensor(xt[:2]),), out / "failure_net.onnx", input_names=["readings"],
                      output_names=["scores"], dynamic_shapes={"x": {0: torch.export.Dim("machines")}},
                      external_data=False, verbose=False)
    np.savez(out / "check.npz", x=xt[:20], prob=prob[:20])  # used by a test
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    for machine_type in TYPES.values():
        train(machine_type)

"""The two machine types. To add a third one you need: an entry here, a simulator (or real data)
in ml/simulate.py, a manual in data/, and one training run. The agent itself does not change."""
from dataclasses import dataclass

WINDOW = 48   # the model looks at the last 48 hourly readings
HORIZON = 48  # and answers: will this machine fail in the next 48 hours?


@dataclass(frozen=True, eq=False)
class MachineType:
    key: str
    industry: str
    name: str
    sensors: list[tuple[str, str, str]]  # key, name, unit. The last one is always the workload.
    faults: dict[str, str]               # key -> plain words
    safety: list[str]                    # manual pages added to every ticket
    prefix: str                          # machine names look like CT-01
    fleet: list[tuple[str, int]]         # demo machines: fault, hours left before it fails

    @property
    def classes(self) -> list[str]:
        return ["healthy", *self.faults]


CT = MachineType(
    key="ct", industry="Medical", name="CT scanner",
    sensors=[("coolant_temp", "Coolant temperature", "°C"), ("coolant_flow", "Coolant flow", "L/min"),
             ("tube_vibration", "X-ray tube vibration", "mm/s"), ("fan_speed", "Fan speed", "rpm"),
             ("load", "Scan load", "%")],
    faults={"cooling_pump": "Cooling pump wearing out", "tube_bearing": "X-ray tube bearing wearing out",
            "air_filter": "Air filter blocked"},
    safety=["M-501", "M-502"], prefix="CT",
    fleet=[("healthy", 0), ("cooling_pump", 14), ("healthy", 0), ("tube_bearing", 16), ("air_filter", 12)])

MOULD = MachineType(
    key="mould", industry="Automotive", name="Injection moulding machine (car parts)",
    sensors=[("barrel_temp", "Barrel temperature", "°C"), ("oil_pressure", "Hydraulic oil pressure", "bar"),
             ("motor_current", "Motor current", "A"), ("cycle_time", "Cycle time", "s"),
             ("load", "Production load", "%")],
    faults={"heater_band": "Heater band failing", "hydraulic_pump": "Hydraulic pump wearing out",
            "screw_wear": "Plasticizing screw worn"},
    safety=["A-501", "A-502"], prefix="IM",
    fleet=[("healthy", 0), ("heater_band", 14), ("hydraulic_pump", 12), ("healthy", 0), ("screw_wear", 14)])

TYPES = {t.key: t for t in (CT, MOULD)}

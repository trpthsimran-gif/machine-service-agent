"""Makes the sample files in the samples folder. Run: python -m ml.make_samples (needs reportlab)"""
import csv
from pathlib import Path

import numpy as np
from openpyxl import Workbook
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate

from app.machines import CT, MOULD
from ml.simulate import simulate_run

OUT = Path("samples")
OUT.mkdir(exist_ok=True)


def table(machine, fault, seed, hours_left):
    data, _ = simulate_run(np.random.default_rng(seed), machine, fault)
    data = data[:len(data) - hours_left][-168:]
    return [["Hour", *(f"{n} ({u})" for _, n, u in machine.sensors)],
            *([i, *map(float, row.round(2))] for i, row in enumerate(data.astype(float), start=1))]


for name, rows in {"mould_failing_pump.csv": table(MOULD, "hydraulic_pump", 5, 14),
                   "mould_healthy.csv": table(MOULD, "healthy", 6, 0)}.items():
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)

book = Workbook()
for row in table(CT, "tube_bearing", 5, 14):
    book.active.append(row)
book.save(OUT / "ct_failing_bearing.xlsx")

look = getSampleStyleSheet()
pages = [
    ("Service Manual, Model X-900 (made-up sample)", "This manual is for software testing only. It covers the injection moulding machine X-900."),
    ("Hydraulic pump service", "Signs: hydraulic oil pressure falls and motor current rises. Likely cause: the hydraulic pump is worn. "
     "Fix: 1. Stop the machine and release the hydraulic pressure. 2. Take an oil sample. 3. Replace hydraulic pump with kit HX-900. "
     "4. Fill the pump with oil before the first start. 5. Run the machine without plastic for 15 minutes."),
    ("Heater band service", "Signs: barrel temperature falls. Likely cause: broken heater band. "
     "Fix: 1. Let the barrel cool down. 2. Replace the heater band with part HX-210. 3. Heat up slowly for 45 minutes."),
]
story = []
for title, text in pages:
    story += [Paragraph(title, look["Heading1"]), Paragraph(text, look["BodyText"]), PageBreak()]
SimpleDocTemplate(str(OUT / "mould_sample_manual.pdf")).build(story[:-1])

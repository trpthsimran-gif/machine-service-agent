"""Reads files that a user uploads, and refuses them with a clear reason when something is wrong."""
import csv
import io
import re
import zipfile
from functools import lru_cache

import numpy as np

from app.machines import MachineType
from ml.simulate import make_runs

MIN_HOURS, MAX_HOURS = 72, 5000
MAX_BYTES = 5_000_000
MAX_PAGES = 100


class BadFile(ValueError):
    """The message is shown to the user."""


def _plain(text) -> str:
    """'Coolant flow (L/min)' and 'coolant_flow' both become 'coolantflow'."""
    return re.sub(r"[^a-z]", "", re.sub(r"\(.*?\)", "", str(text or "")).lower())


def _rows(filename: str, content: bytes) -> list[list]:
    if filename.lower().endswith(".csv"):
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise BadFile("The CSV file must be saved as UTF-8.") from None
        first = text.split("\n", 1)[0]
        return list(csv.reader(io.StringIO(text), delimiter=";" if first.count(";") > first.count(",") else ","))
    if filename.lower().endswith(".xlsx"):
        from openpyxl import load_workbook
        try:
            if sum(i.file_size for i in zipfile.ZipFile(io.BytesIO(content)).infolist()) > 50_000_000:
                raise BadFile("The Excel file is too large.")
            book = load_workbook(io.BytesIO(content), read_only=True, data_only=True)
            sheet = book.worksheets[0]
            return [list(r) for r in sheet.iter_rows(values_only=True, max_row=MAX_HOURS + 2, max_col=50)]
        except BadFile:
            raise
        except Exception:
            raise BadFile("This Excel file could not be opened.") from None
    raise BadFile("Please upload a .csv or .xlsx file.")


@lru_cache
def known_range(machine: MachineType) -> tuple[np.ndarray, np.ndarray]:
    """The values the model saw in training, made a bit wider. Outside this it can only guess."""
    data = np.concatenate([r[0] for r in make_runs(11, 60, machine)])
    low, high = np.percentile(data, [0.1, 99.9], axis=0)
    room = (high - low) * 0.25
    return low - room, high + room


def read_readings(machine: MachineType, filename: str, content: bytes) -> np.ndarray:
    rows = [r for r in _rows(filename, content) if any(str(c or "").strip() for c in r)]
    if not rows:
        raise BadFile("The file is empty.")
    header = [_plain(c) for c in rows[0]]
    columns = []
    for key, name, _ in machine.sensors:
        names = {_plain(key), _plain(name)}
        found = [i for i, h in enumerate(header) if h in names]
        if len(found) != 1:
            raise BadFile(f"Column '{name}' is {'missing' if not found else 'there more than once'}. "
                          f"A {machine.name} file needs: {', '.join(n for _, n, _ in machine.sensors)}.")
        columns.append(found[0])
    if not MIN_HOURS <= len(rows) - 1 <= MAX_HOURS:
        raise BadFile(f"The file has {len(rows) - 1} rows. It needs {MIN_HOURS} to {MAX_HOURS}, one per hour, oldest first.")
    data = np.empty((len(rows) - 1, len(columns)), dtype=np.float32)
    for r, row in enumerate(rows[1:]):
        for c, col in enumerate(columns):
            try:
                data[r, c] = float(row[col])
            except (IndexError, TypeError, ValueError):
                raise BadFile(f"Row {r + 2}, column '{machine.sensors[c][1]}' is not a number.") from None
    if not np.isfinite(data).all():
        raise BadFile("Some values are not real numbers.")
    low, high = known_range(machine)
    for c, (_, name, unit) in enumerate(machine.sensors):
        middle = float(np.median(data[:, c]))
        if not low[c] <= middle <= high[c]:
            raise BadFile(f"{name} is usually {middle:.1f} in this file, but the model only knows about "
                          f"{max(low[c], 0):.0f} to {high[c]:.0f} {unit}. Check the unit and the machine type.")
    return data


def read_manual(filename: str, content: bytes) -> list[dict]:
    """Turns a PDF into searchable pieces. Each piece remembers its page number."""
    from pypdf import PdfReader
    if not filename.lower().endswith(".pdf"):
        raise BadFile("Please upload a .pdf file.")
    try:
        pdf = PdfReader(io.BytesIO(content))
        if pdf.is_encrypted:
            raise BadFile("This PDF has a password. Please upload one without a password.")
        if len(pdf.pages) > MAX_PAGES:
            raise BadFile(f"This PDF has {len(pdf.pages)} pages. The limit is {MAX_PAGES}.")
        texts = [page.extract_text() or "" for page in pdf.pages]
    except BadFile:
        raise
    except Exception:
        raise BadFile("This PDF could not be read.") from None
    pieces = []
    for number, text in enumerate(texts, start=1):
        text = " ".join(text.replace("<", " ").replace(">", " ").split())
        parts = [text[i:i + 2500] for i in range(0, len(text), 2300)]  # long pages overlap a little
        for part, piece in enumerate(parts, start=1):
            if len(piece) > 40:
                pieces.append({"id": f"P-{number}" + (f"-{part}" if len(parts) > 1 else ""),
                               "title": f"{filename[:60]}, page {number}", "text": piece})
    if not pieces:
        raise BadFile("No text was found. Scanned pages do not work, because they are only pictures.")
    return pieces

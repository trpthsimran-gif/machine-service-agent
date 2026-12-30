"""The web app: page, API and dashboard numbers."""
import logging
import os
import secrets
import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from pydantic import BaseModel, Field

from app import agent, manual, model, servicenow, uploads
from app.db import Database
from app.machines import TYPES
from app.writer import MODEL, TemplateWriter, get_writer
from ml.simulate import demo_fleet

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("service-agent")
app = FastAPI(title="Machine Service Agent")
FLEETS = {key: demo_fleet(machine) for key, machine in TYPES.items()}
FLEET = {name: (TYPES[key], data) for key, fleet in FLEETS.items() for name, data in fleet.items()}
login = HTTPBasic(auto_error=False)


def guard(who: HTTPBasicCredentials | None = Depends(login)):
    """When APP_PASSWORD is set, the browser asks for it. The user name can be anything."""
    password = os.getenv("APP_PASSWORD", "")
    if password and not (who and secrets.compare_digest(who.password.encode(), password.encode())):
        raise HTTPException(401, "Password needed", headers={"WWW-Authenticate": "Basic"})


_lock = threading.Lock()  # the page sends several requests at once, but these must be made only once


@lru_cache
def _make_database():
    return Database()


@lru_cache
def _make_robot():
    return agent.build(get_writer())


def database():
    with _lock:
        return _make_database()


def robot():
    with _lock:
        return _make_robot()


class Review(BaseModel):
    decision: Literal["APPROVED", "REJECTED"]
    reviewer: str = Field(min_length=1, max_length=100)
    note: str = Field(default="", max_length=2000)


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/", dependencies=[Depends(guard)])
def page():
    return FileResponse(Path(__file__).parent / "static/index.html")


MAX_UPLOADS = 20
SAMPLES = Path(__file__).parent.parent / "samples"


def uploaded_machines() -> dict:
    return {f"UP-{u['id']}": (TYPES[u["machine_type"]], np.array(u["content"], dtype=np.float32), u)
            for u in database().uploads("readings") if u["machine_type"] in TYPES}


def view(name, machine, data, upload=None):
    return {"id": name, **model.check(machine, data), "readings": data[-168:].astype(float).round(1).tolist(),
            "upload": upload and {"id": upload["id"], "filename": upload["filename"]}}


@app.get("/api/machines", dependencies=[Depends(guard)])
def machines():
    mine = uploaded_machines()
    manuals = {u["machine_type"]: {"id": u["id"], "filename": u["filename"]} for u in database().uploads("manual")}
    return [{"key": t.key, "industry": t.industry, "name": t.name, "manual": manuals.get(t.key),
             "sensors": [{"name": n, "unit": u} for _, n, u in t.sensors],
             "samples": sorted(p.name for p in SAMPLES.glob(f"{t.key}_*")),
             "machines": [view(name, t, data) for name, data in FLEETS[t.key].items()]
                         + [view(name, t, data, up) for name, (kind, data, up) in mine.items() if kind is t]}
            for t in TYPES.values()]


@app.post("/api/uploads/{kind}/{type_key}", dependencies=[Depends(guard)], status_code=201)
async def upload(kind: Literal["readings", "manual"], type_key: str, filename: str, request: Request):
    if type_key not in TYPES:
        raise HTTPException(404, "Machine type not found")
    content = bytearray()
    async for part in request.stream():  # stop early, so a huge file never fills the memory
        content += part
        if len(content) > uploads.MAX_BYTES:
            raise HTTPException(413, "The file is too large. The limit is 5 MB.")

    def save():
        machine, db = TYPES[type_key], database()
        if kind == "manual":
            pages = uploads.read_manual(filename, bytes(content))
            db.add_upload(kind, type_key, filename, pages)
            return {"message": f"Manual saved, {len(pages)} searchable parts. New {machine.name} tickets will use it."}
        if len(db.uploads(kind)) >= MAX_UPLOADS:
            raise HTTPException(409, "There are too many uploaded files. Please remove one first.")
        data = uploads.read_readings(machine, filename, bytes(content))
        number = db.add_upload(kind, type_key, filename, data.astype(float).round(3).tolist())
        return {"id": f"UP-{number}", "message": f"File saved as UP-{number}, {len(data)} hours."}

    try:
        return await run_in_threadpool(save)
    except uploads.BadFile as error:
        raise HTTPException(400, str(error))


@app.delete("/api/uploads/{upload_id}", dependencies=[Depends(guard)])
def remove_upload(upload_id: int):
    if not database().delete_upload(upload_id):
        raise HTTPException(404, "File not found")
    return {"ok": True}


@app.get("/samples/{name}", dependencies=[Depends(guard)])
def sample(name: str):
    if name not in {p.name for p in SAMPLES.iterdir()}:
        raise HTTPException(404, "File not found")
    return FileResponse(SAMPLES / name, filename=name)


@app.post("/api/machines/{name}/check", dependencies=[Depends(guard)])
def check(name: str):
    db, start = database(), time.perf_counter()
    found = FLEET.get(name) or uploaded_machines().get(name)
    if not found:
        raise HTTPException(404, "Machine not found")
    machine, readings = found[:2]
    own_manual = next((u["content"] for u in db.uploads("manual") if u["machine_type"] == machine.key), None)
    if db.open_ticket(name):  # do not pay for a second AI draft
        return {"status": "ALARM", "message": "There is already an open ticket for this machine."}
    try:
        result = robot().invoke({"machine": machine, "readings": readings, "own_manual": own_manual})
    except Exception:
        log.exception("check failed machine=%s", name)
        db.add_check(machine=name, result="ERROR", seconds=time.perf_counter() - start)
        raise HTTPException(502, "The check failed. Please try again later.")
    seen = result["prediction"]
    db.add_check(machine=name, result=seen["status"], seconds=time.perf_counter() - start,
                 refused=result["refused"], tokens_in=result["tokens_in"], tokens_out=result["tokens_out"])
    if seen["status"] != "ALARM":
        text = {"OK": "No failure expected in the next 48 hours.",
                "WATCH": "The signs are not clear yet. Check this machine again in 6 hours."}
        return {"status": seen["status"], "message": text[seen["status"]]}
    draft = result["draft"]
    pages = [p for p in result["pages"] if p["id"] in draft.manual_ids]
    db.add_ticket(name, {"machine_type": machine.name, "fault": machine.faults[seen["fault"]], "risk": seen["risk"], "facts": result["facts"],
                         "cause": draft.cause, "steps": draft.steps, "pages": pages, "safety": manual.safety(machine),
                         "written_by": result["written_by"]})
    return {"status": "ALARM", "message": "A ticket was drafted. An engineer must review it."}


@app.get("/api/tickets", dependencies=[Depends(guard)])
def tickets():
    return {"servicenow": servicenow.enabled(), "tickets": database().tickets()}


@app.post("/api/tickets/{ticket_id}/review", dependencies=[Depends(guard)])
def review(ticket_id: int, body: Review):
    """The decision is saved first. Then an approved ticket goes to ServiceNow, if that is turned on."""
    if not database().review(ticket_id, body.decision, body.reviewer, body.note):
        raise HTTPException(409, "This ticket does not exist or was already reviewed.")
    if body.decision == "APPROVED" and servicenow.enabled():
        send_to_servicenow(ticket_id)
    return {"ok": True}


@app.post("/api/tickets/{ticket_id}/send", dependencies=[Depends(guard)])
def send_again(ticket_id: int):
    """For a ticket that was approved but could not be sent."""
    ticket = database().ticket(ticket_id)
    if not ticket or ticket["status"] != "APPROVED" or not servicenow.enabled():
        raise HTTPException(409, "Only an approved ticket can be sent, and ServiceNow must be turned on.")
    send_to_servicenow(ticket_id)
    return {"ok": True}


_sending = threading.Lock()


def send_to_servicenow(ticket_id: int):
    with _sending:  # one at a time, so a double click cannot make two incidents
        ticket = database().ticket(ticket_id)
        if ticket["incident"]:
            return
        try:
            number, problem = servicenow.send(ticket), None
        except servicenow.ServiceNowError as error:
            log.warning("servicenow ticket=%s problem=%s", ticket_id, error)
            number, problem = None, str(error)[:300]
        database().save_sending(ticket_id, number, problem)


@app.get("/api/stats", dependencies=[Depends(guard)])
def stats():
    use = database().stats()
    # Prices per 1 million tokens. They are 0 on the free tier, so set them if you pay.
    cost = (use["tokens_in"] * float(os.getenv("PRICE_IN", "0")) + use["tokens_out"] * float(os.getenv("PRICE_OUT", "0"))) / 1e6
    return {"exams": [{"name": t.name, **model.metrics(t.key)} for t in TYPES.values()],
            "use": {**use, "cost_usd": round(cost, 4)},
            "writer": MODEL if os.getenv("GEMINI_API_KEY") else TemplateWriter.name}

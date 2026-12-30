import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import agent, main, manual, model, servicenow
from app.db import Base, Database
from app.machines import CT, MOULD, TYPES
from app.writer import Draft, TemplateWriter

ROOT = Path(__file__).parent.parent
FLEET = main.FLEET


def run(name, writer):
    machine, readings = FLEET[name]
    return agent.build(writer).invoke({"machine": machine, "readings": readings})


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    for name in ("APP_PASSWORD", "SERVICENOW_URL", "SERVICENOW_USER", "SERVICENOW_PASSWORD"):
        monkeypatch.delenv(name, raising=False)
    db = Database(os.getenv("TEST_DATABASE_URL") or f"sqlite:///{tmp_path}/t.db")
    Base.metadata.drop_all(db.engine)
    Base.metadata.create_all(db.engine)
    monkeypatch.setattr(main, "database", lambda: db)
    monkeypatch.setattr(main, "robot", lambda: agent.build(TemplateWriter()))
    yield TestClient(main.app)
    db.engine.dispose()


# ---- model ----
@pytest.mark.parametrize("key", TYPES)
def test_onnx_file_gives_the_same_answers_as_pytorch(key):
    saved = np.load(ROOT / f"model/{key}/check.npz")
    assert np.allclose(model.probabilities(key, saved["x"]), saved["prob"], atol=1e-4)


@pytest.mark.parametrize("key", TYPES)
def test_saved_scores_beat_the_simple_rule(key):
    m = model.metrics(key)
    assert m["model"]["f1"] > m["simple_rule"]["f1"] and m["model"]["false_alarms"] <= m["simple_rule"]["false_alarms"]


def test_bad_readings_are_refused():
    with pytest.raises(ValueError):
        model.check(CT, np.zeros((10, 5)))
    broken = FLEET["CT-01"][1].copy()
    broken[-1, 0] = np.nan
    with pytest.raises(ValueError):
        model.check(CT, broken)


# ---- agent ----
@pytest.mark.parametrize("machine,page", [("CT-02", "M-101"), ("CT-04", "M-201"), ("CT-05", "M-301"),
                                          ("IM-02", "A-101"), ("IM-03", "A-201"), ("IM-05", "A-301")])
def test_failing_machines_get_the_right_page(machine, page):
    result = run(machine, TemplateWriter())
    assert result["prediction"]["status"] == "ALARM"
    assert result["draft"].manual_ids == [page] and result["problem"] == "" and result["refused"] == 0


class FakeAI:
    name = "fake"

    def __init__(self, *drafts):
        self.drafts, self.problems = list(drafts), []

    def write(self, machine, fault, facts, pages, problem=""):
        self.problems.append(problem)
        return self.drafts.pop(0), 100, 10


GOOD = Draft(cause="Worn pump.", steps=["1. Replace pump kit PK-20 if flow stays below 10 L/min."], manual_ids=["M-101"])


@pytest.mark.parametrize("bad", [
    GOOD.model_copy(update={"steps": ["Replace part ZZ-9."]}),
    GOOD.model_copy(update={"steps": ["Tighten to 77 Nm."]}),
    GOOD.model_copy(update={"manual_ids": ["M-999"]}),
    GOOD.model_copy(update={"steps": []}),
])
def test_wrong_draft_is_refused_then_corrected(bad):
    ai = FakeAI(bad, GOOD)
    result = run("CT-02", ai)
    assert result["draft"] == GOOD and result["refused"] == 1
    assert ai.problems[0] == "" and ai.problems[1]          # the AI is told what was wrong
    assert (result["tokens_in"], result["tokens_out"]) == (200, 20)


def test_two_wrong_drafts_use_the_safe_template():
    bad = GOOD.model_copy(update={"steps": ["Tighten to 77 Nm."]})
    result = run("CT-02", FakeAI(bad, bad))
    assert result["written_by"].startswith("template") and "PK-20" in " ".join(result["draft"].steps)


def test_healthy_machine_never_calls_the_ai():
    assert "draft" not in run("CT-01", FakeAI())


def test_manual_search():
    assert manual.search(CT, "coolant flow falls low pump")[0]["id"] == "M-101"
    assert manual.search(MOULD, "oil pressure falls low pump")[0]["id"] == "A-201"
    assert manual.search(CT, "zzz") == []


# ---- web app ----
def test_full_flow(client):
    assert client.post("/api/machines/CT-01/check").json()["status"] == "OK"
    assert client.get("/api/tickets").json() == {"servicenow": False, "tickets": []}
    assert "drafted" in client.post("/api/machines/CT-02/check").json()["message"]
    assert "already" in client.post("/api/machines/CT-02/check").json()["message"]
    ticket = client.get("/api/tickets").json()["tickets"][0]
    assert ticket["status"] == "PENDING" and [p["id"] for p in ticket["body"]["safety"]] == ["M-501", "M-502"]
    url, body = f"/api/tickets/{ticket['id']}/review", {"decision": "APPROVED", "reviewer": "Engineer A"}
    assert client.post(url, json={**body, "reviewer": ""}).status_code == 422
    assert client.post(url, json=body).status_code == 200
    assert client.post(url, json={**body, "decision": "REJECTED"}).status_code == 409  # cannot be changed
    use = client.get("/api/stats").json()["use"]
    assert use["checks"] == 2 and use["tickets"] == {"APPROVED": 1} and use["errors"] == 0
    assert client.post("/api/machines/CT-99/check").status_code == 404


def test_database_refuses_two_open_tickets(client):
    db = main.database()
    assert db.add_ticket("CT-02", {}) and not db.add_ticket("CT-02", {})


def test_many_first_requests_make_one_database(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path}/new.db")
    main._make_database.cache_clear()
    with ThreadPoolExecutor(20) as pool:
        found = list(pool.map(lambda _: main.database(), range(20)))
    assert len(set(map(id, found))) == 1
    main._make_database.cache_clear()


def test_errors_are_counted(client, monkeypatch):
    monkeypatch.setattr(main, "robot", lambda: agent.build(FakeAI()))  # no drafts left, so it crashes
    assert client.post("/api/machines/CT-02/check").status_code == 502
    assert client.get("/api/stats").json()["use"]["errors"] == 1


def test_password(client, monkeypatch):
    monkeypatch.setenv("APP_PASSWORD", "abc")
    assert client.get("/api/tickets").status_code == 401
    assert client.get("/api/tickets", auth=("me", "abc")).status_code == 200
    assert client.get("/health").status_code == 200


# ---- ServiceNow, with a stand-in that behaves like its Table API ----
class FakeServiceNow:
    def __init__(self):
        self.incidents, self.mode = [], "ok"

    def __call__(self, request):
        if self.mode == "asleep":
            return httpx.Response(200, text="<html>Your instance is hibernating</html>")
        if self.mode == "login":
            return httpx.Response(401, json={"error": "no"})
        if self.mode == "down":
            raise httpx.ConnectError("no network")
        assert request.url.path == "/api/now/table/incident" and request.headers["authorization"].startswith("Basic ")
        if request.method == "GET":
            uid = request.url.params["sysparm_query"].removeprefix("correlation_id=")
            return httpx.Response(200, json={"result": [i for i in self.incidents if i["correlation_id"] == uid]})
        self.incidents.append({**json.loads(request.content), "number": f"INC{len(self.incidents) + 1:07d}"})
        if self.mode == "answer lost":
            raise httpx.ReadTimeout("too slow")
        return httpx.Response(201, json={"result": self.incidents[-1]})


@pytest.fixture
def snow(client, monkeypatch):
    for name, value in (("URL", "https://dev1.service-now.com/"), ("USER", "api"), ("PASSWORD", "top-secret")):
        monkeypatch.setenv(f"SERVICENOW_{name}", value)
    fake, real = FakeServiceNow(), servicenow.send
    monkeypatch.setattr(servicenow, "send", lambda ticket: real(ticket, httpx.MockTransport(fake)))
    client.post("/api/machines/IM-03/check")
    return fake


def decide(client, decision):
    ticket = client.get("/api/tickets").json()["tickets"][0]
    client.post(f"/api/tickets/{ticket['id']}/review", json={"decision": decision, "reviewer": "Engineer A"})
    return client.get("/api/tickets").json()["tickets"][0]


def test_only_approved_tickets_reach_servicenow(client, snow):
    assert snow.incidents == []                                   # a waiting ticket is never sent
    ticket = decide(client, "REJECTED")
    assert snow.incidents == [] and ticket["incident"] is None
    assert client.post(f"/api/tickets/{ticket['id']}/send").status_code == 409


def test_approved_ticket_becomes_one_incident(client, snow):
    ticket = decide(client, "APPROVED")
    assert ticket["incident"] == "INC0000001"
    client.post(f"/api/tickets/{ticket['id']}/send")
    assert len(snow.incidents) == 1
    text = snow.incidents[0]["description"]
    assert "HP-7" in text and "Engineer A" in text and "lock the main switch" in text


@pytest.mark.parametrize("mode,words", [("asleep", "asleep"), ("login", "refused the login"), ("down", "could not be reached")])
def test_servicenow_problem_keeps_the_decision_and_can_be_retried(client, snow, mode, words):
    snow.mode = mode
    ticket = decide(client, "APPROVED")
    assert ticket["status"] == "APPROVED" and ticket["incident"] is None
    assert words in ticket["send_error"] and "top-secret" not in ticket["send_error"]
    snow.mode = "ok"
    client.post(f"/api/tickets/{ticket['id']}/send")
    ticket = client.get("/api/tickets").json()["tickets"][0]
    assert ticket["incident"] == "INC0000001" and ticket["send_error"] is None


def test_lost_answer_does_not_make_a_second_incident(client, snow):
    snow.mode = "answer lost"
    ticket = decide(client, "APPROVED")
    snow.mode = "ok"
    client.post(f"/api/tickets/{ticket['id']}/send")
    assert len(snow.incidents) == 1


# ---- uploads ----
def send(client, kind, key, filename, content):
    return client.post(f"/api/uploads/{kind}/{key}", params={"filename": filename}, content=content)


def sample(name):
    return (ROOT / "samples" / name).read_bytes()


@pytest.mark.parametrize("key,name,status,fault", [
    ("mould", "mould_failing_pump.csv", "ALARM", "hydraulic_pump"), ("mould", "mould_healthy.csv", "OK", None),
    ("ct", "ct_failing_bearing.xlsx", "ALARM", "tube_bearing")])
def test_sample_files(client, key, name, status, fault):
    reply = send(client, "readings", key, name, sample(name))
    assert reply.status_code == 201, reply.text
    shown = next(m for t in client.get("/api/machines").json() for m in t["machines"] if m["id"] == reply.json()["id"])
    assert (shown["status"], shown["fault"]) == (status, fault)
    assert client.post(f"/api/machines/{shown['id']}/check").json()["status"] == status
    assert client.delete(f"/api/uploads/{shown['upload']['id']}").status_code == 200
    assert client.post(f"/api/machines/{shown['id']}/check").status_code == 404


GOOD_CSV = (ROOT / "samples/mould_healthy.csv").read_text("utf-8")


@pytest.mark.parametrize("key,name,text,words", [
    ("ct", "a.csv", GOOD_CSV, "Column 'Coolant temperature' is missing"),
    ("mould", "a.txt", GOOD_CSV, ".csv or .xlsx"),
    ("mould", "a.xlsx", GOOD_CSV, "could not be opened"),
    ("mould", "a.csv", "", "empty"),
    ("mould", "a.csv", "\n".join(GOOD_CSV.splitlines()[:50]), "49 rows"),
    ("mould", "a.csv", GOOD_CSV.replace("\n2,", "\n2,abc", 1), "Row 3, column 'Barrel temperature' is not a number"),
    ("mould", "a.csv", GOOD_CSV.replace("\n2,", "\n2,nan,", 1).replace("nan,", "nan", 0), "not real numbers"),
])
def test_bad_sensor_files_get_a_clear_reason(client, key, name, text, words):
    reply = send(client, "readings", key, name, text.encode())
    assert reply.status_code == 400 and words in reply.json()["detail"], reply.text


def test_wrong_unit_is_refused(client):
    rows = [r.split(",") for r in GOOD_CSV.splitlines()]
    for r in rows[1:]:
        r[1] = str(float(r[1]) * 1.8 + 32)  # Fahrenheit
    reply = send(client, "readings", "mould", "a.csv", "\n".join(map(",".join, rows)).encode())
    assert reply.status_code == 400 and "Check the unit" in reply.json()["detail"]


def test_semicolon_file_works(client):
    assert send(client, "readings", "mould", "a.csv", GOOD_CSV.replace(",", ";").encode()).status_code == 201


def test_ticket_uses_the_uploaded_manual(client):
    assert send(client, "manual", "mould", "my.pdf", sample("mould_sample_manual.pdf")).status_code == 201
    client.post("/api/machines/IM-03/check")
    body = client.get("/api/tickets").json()["tickets"][0]["body"]
    assert "HX-900" in " ".join(body["steps"]) and "HP-7" not in str(body["steps"]) and body["pages"][0]["title"] == "my.pdf, page 2"
    client.post("/api/machines/IM-05/check")  # the uploaded manual says nothing about the screw
    body = client.get("/api/tickets").json()["tickets"][0]["body"]
    assert body["steps"] == ["A specialist must decide the repair."] and body["pages"] == []
    client.post("/api/machines/CT-02/check")  # the other machine type keeps its own manual
    assert "PK-20" in " ".join(client.get("/api/tickets").json()["tickets"][0]["body"]["steps"])


def test_bad_manuals_and_big_files(client):
    from pypdf import PdfWriter
    import io
    blank, locked = PdfWriter(), PdfWriter()
    for w in (blank, locked):
        w.add_blank_page(100, 100)
    locked.encrypt("x")
    for writer, words in ((blank, "Scanned pages"), (locked, "password")):
        out = io.BytesIO()
        writer.write(out)
        assert words in send(client, "manual", "ct", "a.pdf", out.getvalue()).json()["detail"]
    assert "could not be read" in send(client, "manual", "ct", "a.pdf", b"hello").json()["detail"]
    assert send(client, "manual", "ct", "a.pdf", b"x" * 5_000_001).status_code == 413
    assert send(client, "manual", "boat", "a.pdf", b"x").status_code == 404
    assert client.get("/samples/..%2Fapp%2Fmain.py").status_code == 404


def test_a_new_file_never_gets_an_old_number(client):
    first = send(client, "readings", "mould", "a.csv", GOOD_CSV.encode()).json()["id"]
    client.delete(f"/api/uploads/{first[3:]}")
    assert send(client, "readings", "mould", "a.csv", GOOD_CSV.encode()).json()["id"] != first

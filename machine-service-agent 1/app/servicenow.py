"""Sends an APPROVED ticket to ServiceNow as an incident, through its REST Table API.

Turned on only when these three settings exist: SERVICENOW_URL, SERVICENOW_USER, SERVICENOW_PASSWORD.
"""
import os

import httpx


class ServiceNowError(Exception):
    """The message is safe to show on the page. It never contains the password."""


def enabled() -> bool:
    return all(os.getenv(k) for k in ("SERVICENOW_URL", "SERVICENOW_USER", "SERVICENOW_PASSWORD"))


def make_incident(ticket: dict) -> dict:
    b = ticket["body"]
    steps = "\n".join(f"{i}. {s}" for i, s in enumerate(b["steps"], start=1))
    pages = ", ".join(f"[{p['id']}] {p['title']}" for p in b["pages"])
    safety = "\n".join(f"- {p['title']}: {p['text']}" for p in b["safety"])
    return {
        "short_description": f"{ticket['machine']}: {b['fault']}"[:160],
        "description": f"Machine: {b['machine_type']} {ticket['machine']}\nCause: {b['cause']}\n\nSensor facts:\n- "
                       + "\n- ".join(b["facts"]) + f"\n\nSteps:\n{steps}\n\nManual pages: {pages}\n\nSafety:\n{safety}"
                       + f"\n\nDrafted by: {b['written_by']}\nApproved by: {ticket['reviewer']}. Note: {ticket['note'] or 'none'}",
        "urgency": "2", "impact": "2",      # 1 high, 2 medium, 3 low
        "correlation_id": ticket["uid"],    # our own id, used to find the incident again
    }


def send(ticket: dict, transport=None) -> str:
    """Returns the incident number. Sending the same ticket twice gives the same incident back."""
    base = os.environ["SERVICENOW_URL"].rstrip("/")
    if not base.startswith("https://"):
        raise ServiceNowError("SERVICENOW_URL must start with https://")
    login = (os.environ["SERVICENOW_USER"], os.environ["SERVICENOW_PASSWORD"])
    table = f"{base}/api/now/table/incident"
    try:
        with httpx.Client(auth=login, timeout=30, transport=transport, headers={"Accept": "application/json"}) as web:
            # Look first: if an earlier answer got lost, the incident may already exist.
            found = _result(web.get(table, params={"sysparm_query": f"correlation_id={ticket['uid']}",
                                                   "sysparm_fields": "number", "sysparm_limit": "1"}))
            if found:
                return found[0]["number"]
            return _result(web.post(table, json=make_incident(ticket)))["number"]
    except httpx.HTTPError as error:
        raise ServiceNowError(f"ServiceNow could not be reached ({type(error).__name__}).") from None


def _result(reply: httpx.Response):
    if reply.status_code in (401, 403):
        raise ServiceNowError("ServiceNow refused the login, or this user may not create incidents.")
    try:
        if reply.status_code >= 300:
            raise ValueError
        return reply.json()["result"]
    except (ValueError, KeyError, TypeError):
        # A sleeping free developer instance answers with a web page, not with data.
        raise ServiceNowError(f"Unexpected answer from ServiceNow ({reply.status_code}). "
                              "If this is a free developer instance, it may be asleep. Wake it up and try again.") from None

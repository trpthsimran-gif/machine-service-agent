"""Saves tickets and checks. SQLite file by default, PostgreSQL when DATABASE_URL is set."""
import os
import uuid
from datetime import datetime, timezone

from sqlalchemy import JSON, DateTime, Float, Index, Integer, String, create_engine, delete, func, select, text, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column


def now():
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Ticket(Base):
    __tablename__ = "tickets"
    id: Mapped[int] = mapped_column(primary_key=True)
    uid: Mapped[str] = mapped_column(String(36), unique=True, default=lambda: str(uuid.uuid4()))
    machine: Mapped[str] = mapped_column(String(20))
    status: Mapped[str] = mapped_column(String(10), default="PENDING")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    body: Mapped[dict] = mapped_column(JSON)
    reviewer: Mapped[str | None] = mapped_column(String(100))
    note: Mapped[str | None] = mapped_column(String(2000))
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    incident: Mapped[str | None] = mapped_column(String(40))      # ServiceNow number
    send_error: Mapped[str | None] = mapped_column(String(300))
    # The database itself refuses a second open ticket for the same machine.
    __table_args__ = (Index("one_open_ticket", "machine", unique=True,
                            sqlite_where=text("status = 'PENDING'"), postgresql_where=text("status = 'PENDING'")),)


class Check(Base):
    __tablename__ = "checks"
    id: Mapped[int] = mapped_column(primary_key=True)
    machine: Mapped[str] = mapped_column(String(20))
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    result: Mapped[str] = mapped_column(String(10))  # OK, WATCH, ALARM or ERROR
    seconds: Mapped[float] = mapped_column(Float)
    refused: Mapped[int] = mapped_column(Integer, default=0)
    tokens_in: Mapped[int] = mapped_column(Integer, default=0)
    tokens_out: Mapped[int] = mapped_column(Integer, default=0)


class Upload(Base):
    """An uploaded sensor file or manual."""
    __tablename__ = "uploads"
    __table_args__ = {"sqlite_autoincrement": True}  # never give an old number to a new file
    id: Mapped[int] = mapped_column(primary_key=True)
    kind: Mapped[str] = mapped_column(String(10))   # readings or manual
    machine_type: Mapped[str] = mapped_column(String(20))
    filename: Mapped[str] = mapped_column(String(100))
    content: Mapped[list] = mapped_column(JSON)


class Database:
    def __init__(self, url: str | None = None):
        url = url or os.getenv("DATABASE_URL") or "sqlite:///machines.db"
        for old in ("postgres://", "postgresql://"):  # hosting sites often use these short names
            if url.startswith(old):
                url = "postgresql+psycopg://" + url[len(old):]
        self.engine = create_engine(url, pool_pre_ping=True)
        Base.metadata.create_all(self.engine)

    def add_check(self, **values):
        with Session(self.engine) as s, s.begin():
            s.add(Check(**values))

    def add_ticket(self, machine: str, body: dict) -> bool:
        try:
            with Session(self.engine) as s, s.begin():
                s.add(Ticket(machine=machine, body=body))
            return True
        except IntegrityError:
            return False  # there is already an open ticket

    def open_ticket(self, machine: str) -> bool:
        with Session(self.engine) as s:
            return s.scalar(select(Ticket.id).where(Ticket.machine == machine, Ticket.status == "PENDING")) is not None

    def add_upload(self, kind: str, machine_type: str, filename: str, content: list) -> int:
        with Session(self.engine) as s, s.begin():
            if kind == "manual":  # one manual per machine type, so a new one replaces the old one
                s.execute(delete(Upload).where(Upload.kind == kind, Upload.machine_type == machine_type))
            row = Upload(kind=kind, machine_type=machine_type, filename=filename[-100:], content=content)
            s.add(row)
            s.flush()
            return row.id

    def uploads(self, kind: str) -> list[dict]:
        with Session(self.engine) as s:
            return [{c.name: getattr(u, c.name) for c in Upload.__table__.columns}
                    for u in s.scalars(select(Upload).where(Upload.kind == kind).order_by(Upload.id))]

    def delete_upload(self, upload_id: int) -> bool:
        with Session(self.engine) as s, s.begin():
            return s.execute(delete(Upload).where(Upload.id == upload_id)).rowcount == 1

    def ticket(self, ticket_id: int) -> dict | None:
        with Session(self.engine) as s:
            t = s.get(Ticket, ticket_id)
            return t and {c.name: getattr(t, c.name) for c in Ticket.__table__.columns}

    def save_sending(self, ticket_id: int, incident: str | None, error: str | None):
        with Session(self.engine) as s, s.begin():
            s.execute(update(Ticket).where(Ticket.id == ticket_id).values(incident=incident, send_error=error))

    def tickets(self) -> list[dict]:
        with Session(self.engine) as s:
            rows = s.scalars(select(Ticket).order_by(Ticket.id.desc()).limit(50))
            return [{c.name: getattr(t, c.name) for c in Ticket.__table__.columns} for t in rows]

    def review(self, ticket_id: int, status: str, reviewer: str, note: str) -> bool:
        """Works only while the ticket is PENDING, so a decision cannot be changed later."""
        with Session(self.engine) as s, s.begin():
            done = s.execute(update(Ticket).where(Ticket.id == ticket_id, Ticket.status == "PENDING")
                             .values(status=status, reviewer=reviewer, note=note, reviewed_at=now()))
            return done.rowcount == 1

    def stats(self) -> dict:
        with Session(self.engine) as s:
            results = dict(s.execute(select(Check.result, func.count()).group_by(Check.result)).all())
            tickets = dict(s.execute(select(Ticket.status, func.count()).group_by(Ticket.status)).all())
            seconds, refused, t_in, t_out = s.execute(select(
                func.avg(Check.seconds), func.sum(Check.refused), func.sum(Check.tokens_in), func.sum(Check.tokens_out))).one()
        return {"checks": sum(results.values()), "errors": results.get("ERROR", 0), "tickets": tickets,
                "average_seconds": round(float(seconds or 0), 2), "ai_drafts_refused": int(refused or 0),
                "tokens_in": int(t_in or 0), "tokens_out": int(t_out or 0)}

# Machine Service Agent for Medical and Automotive Equipment

Hospitals and car factories lose time and money when a machine stops without warning. This app watches the sensors, warns before a part fails, finds the fix in the service manual and drafts a repair ticket. **An engineer always decides.** Approved tickets can go to ServiceNow.

One agent serves two machine types: a **CT scanner** and an **injection moulding machine** that makes car parts.

> Demo only. The sensor data is simulated and the manuals are made up. Do not use it on real machines.

## Results

Each model was tested on 200 simulated machines that it never saw in training.

| Machine | Way | Failures caught in time | False alarms on healthy machines | Too early alarms | Middle warning time |
|---|---|---|---|---|---|
| CT scanner | **This model** | 117 of 117 | 4 of 83 | 3 | 44 hours |
| CT scanner | Simple limit rule | 102 of 117 | 5 of 83 | 9 | 22 hours |
| Car parts machine | **This model** | 117 of 117 | 0 of 83 | 1 | 45 hours |
| Car parts machine | Simple limit rule | 112 of 117 | 2 of 83 | 5 | 29 hours |

"In time" means in the last 96 hours before the failure. An alarm needs two checks in a row to agree.

Counted for each 48-hour window, precision and recall are 0.78 and 0.90 for the CT scanner, and 0.81 and 0.90 for the car parts machine.

**Limit of this test:** simulated faults are cleaner than real ones. Real machines would give lower scores, and the models would need training on real data.

## How it works

```
Sensor readings, one per hour
      |
PyTorch model for this machine type: will it fail in the next 48 hours?
      |-- OK     -> stop
      |-- Watch  -> look again in 6 hours
      |-- Alarm
            |
      Search this machine's manual (BM25)
            |
      Gemini writes a draft ticket
            |
      Checks: are the page, part and numbers really in the manual?
            |-- wrong once  -> Gemini tries again
            |-- wrong twice -> a safe copy of the manual page is used
            (no fitting page -> the ticket asks for a specialist)
            |
      Engineer approves or rejects
            |
      Approved -> incident in ServiceNow
```

LangGraph runs these steps and decides which one is next.

## Tools

| Job | Tool |
|---|---|
| Failure models | PyTorch (1D CNN), ONNX Runtime |
| Agent | LangGraph |
| Ticket writer | Google Gemini, or a free template without a key |
| Web app | FastAPI |
| Uploads | openpyxl, pypdf |
| Database | PostgreSQL, or SQLite on your own computer |
| Incidents | ServiceNow REST Table API |
| Packaging | Docker, Docker Compose |
| Tests on every push | Pytest, GitHub Actions |

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest -q
uvicorn app.main:app --port 8080
```

Open http://localhost:8080, choose Medical or Automotive, open a machine with a red alarm and click **Check with agent**.

**With PostgreSQL:** `docker compose up --build`

## Check your own files

Use only made-up files. Everyone who can open the page can see them.

| File | Rules |
|---|---|
| **Sensor file** (.csv, .xlsx) | One row per hour, oldest first, 72 to 5000 rows. Column names like in the sample files |
| **Service manual** (.pdf) | Up to 100 pages with real text, not scanned pictures. It replaces the demo manual for that machine type |

Ready files are in `samples/`. A file with a wrong unit, a missing column or a broken value is refused with a clear reason. If the manual has no fitting page, the ticket says so and does not invent steps.

## Settings

Nothing here is required. Never write a key or password in the code or on GitHub.

| Name | What it does |
|---|---|
| `GEMINI_API_KEY` | Turns on the real AI writer. Without it, the template is used |
| `GEN_MODEL` | Gemini model name |
| `DATABASE_URL` | PostgreSQL address. Without it, a SQLite file is used |
| `SERVICENOW_URL`, `SERVICENOW_USER`, `SERVICENOW_PASSWORD` | Turns on ServiceNow. All three are needed |
| `APP_PASSWORD` | Asks for a password. Set this when the app is online |
| `PRICE_IN`, `PRICE_OUT` | Price per 1 million tokens, for the cost on the dashboard |

## ServiceNow

- Only an **approved** ticket is sent.
- The decision is saved first. If ServiceNow is down, the ticket stays approved and a **Send to ServiceNow** button appears.
- Every ticket has its own id, so sending it twice does not make two incidents.

For real use, create a separate ServiceNow user that may only create and read incidents, and use OAuth in place of a password.

## Add another machine type

1. Add an entry in `app/machines.py`.
2. Add its data in `ml/simulate.py`, or use real data.
3. Add a manual in `data/`.
4. Run `pip install -r requirements-train.txt` and `python -m ml.train`.

The agent, checks, tickets and web page stay the same.

## Files

| File | Job |
|---|---|
| `app/machines.py` | The two machine types |
| `ml/simulate.py`, `ml/train.py` | Make the data, train and test the models |
| `app/model.py` | Runs the saved models |
| `app/manual.py` | Searches the manuals |
| `app/uploads.py` | Reads and checks uploaded files |
| `ml/make_samples.py` | Makes the sample files |
| `app/writer.py` | Gemini and template writers |
| `app/agent.py` | The LangGraph agent and its checks |
| `app/servicenow.py` | Sends approved tickets |
| `app/db.py` | Tickets and dashboard numbers |
| `app/main.py`, `app/static/index.html` | API and web page |

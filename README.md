# Conversational RAG API

Upload a guide, ask follow-up questions with document citations, and book an interview in the same chat. FastAPI exposes two task endpoints.

| Endpoint | Request | Successful response |
| --- | --- | --- |
| `POST /api/documents/ingest` | Multipart `file` and optional chunk settings | Document UUID, strategy, chunk count, and `indexed` status |
| `POST /api/chat` | JSON with `session_id` and `message` | Answer, cited sources, and booking status when applicable |

## Run locally

You need Python 3.11 or later, Docker Compose, and an OpenAI-compatible model provider. The provider must support batched float embeddings at `/embeddings` and JSON-object responses at `/chat/completions`. The API runs on the host. Compose runs PostgreSQL, Redis, and Qdrant.

Run these PowerShell commands from the repository root to create a virtual environment and install the application, test suite, and developer tools (Ruff and Mypy).

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test,dev]"
if (!(Test-Path .env)) { Copy-Item .env.example .env }
```

On macOS or Linux, use `python3 -m venv .venv`, `.venv/bin/python -m pip install -e ".[test,dev]"`, and `test -f .env || cp .env.example .env`. Use `.venv/bin/python` for the remaining Python commands.

Set these values in your local `.env`. The example file also lists the service URLs and retrieval settings. [Environment template](.env.example)

| Setting | Value to supply |
| --- | --- |
| `POSTGRES_PASSWORD` | A password for the local Compose database. The template uses user and database `rag` and host port `55432`. |
| `MODEL_BASE_URL` | The provider's API root, including `/v1` if required. Both models use this root. |
| `MODEL_API_KEY` | The provider credential. Leave empty for a local provider without authentication. |
| `EMBEDDING_MODEL` | An embedding model ID supported by the provider. Ingestion and search share it. |
| `CHAT_MODEL` | A chat model ID on the same provider that supports JSON output. |

```powershell
docker compose up -d --wait
.\.venv\Scripts\python.exe -m scripts.check_services
.\.venv\Scripts\python.exe -m app.db.database
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

The service check should report all three services ready. The database command creates the tables and can be rerun. On an existing installation it also converts stored interview schedules into separate date and time columns, preserving the previously reviewed local values. Use the interactive request forms at [Swagger UI](http://127.0.0.1:8000/docs). To stop, press Ctrl+C in the API terminal and run `docker compose down`. The named volumes retain your data.

## Try both endpoints

In a second PowerShell terminal, send a small UTF-8 text file as multipart data. You can also upload an unencrypted PDF with selectable text.

```powershell
$base = 'http://127.0.0.1:8000'
'Pinewood orientation starts at 9 AM. Pinewood orientation takes place in Room 27.' |
    curl.exe --fail-with-body -sS -F 'file=@-;filename=guide.txt;type=text/plain' -F 'strategy=paragraph' "$base/api/documents/ingest"
```

The example produces one chunk and returns a document UUID.

```json
{"document_id":"b8ca7f1f-83ed-58c6-ad70-e709207c03a8","strategy":"paragraph","chunk_count":1,"status":"indexed"}
```

`fixed_size` (default) splits text into character windows. `paragraph` packs whole paragraphs and uses overlapping windows inside oversized paragraphs. Optional multipart fields `chunk_size` and `overlap` default to `1000` and `200`. Set overlap to a nonnegative value smaller than chunk size. Retrying the same filename, contents, and settings against the same collection reuses the document ID.

Use the same session ID for each follow-up. This helper sends a JSON request and prints nested source details.

```powershell
$session = [guid]::NewGuid().ToString()
function Send-Chat([string]$message) {
    $body = @{ session_id = $session; message = $message } | ConvertTo-Json
    Invoke-RestMethod -Method Post -Uri "$base/api/chat" -ContentType 'application/json' -Body $body |
        ConvertTo-Json -Depth 5
}
Send-Chat 'When does Pinewood orientation start?'
Send-Chat 'Which room is it in?'
```

With the sample guide, the follow-up should answer **Room 27** and cite the upload. The exact wording varies by model. Each source includes the document UUID, filename, and zero-based chunk index. Insufficient evidence produces an empty source list.

```powershell
$day = (Get-Date).AddDays(30).ToString('yyyy-MM-dd')
Send-Chat "I'd like to book an interview. My name is Rowan Example and my email is rowan@example.org."
Send-Chat "I'd like $day at 4 PM."
```

Look for `collecting`, followed by `awaiting_confirmation` and a review containing the candidate, email, date and time. Correct the time, inspect the revised summary, then explicitly confirm the example booking.

```powershell
Send-Chat 'Change the interview time to 5 PM.'
Send-Chat 'confirm'
```

`confirm` saves the reviewed booking in PostgreSQL and returns `confirmed`. Repeating it reuses the booking. To abandon a pending draft, reply `cancel` before confirmation.

## Repository structure

```text
app/
├── main.py                 # FastAPI app, lifespan, and router registration
├── api/
│   ├── routes.py           # The two HTTP endpoints
│   └── dependencies.py     # Request-scoped access to application services
├── core/
│   ├── config.py            # Environment-based settings
│   └── errors.py            # Shared dependency errors
├── db/
│   ├── database.py          # PostgreSQL connections and schema initialization
│   └── models.py            # SQLAlchemy document and booking models
├── ingestion/
│   ├── extraction.py        # PDF and TXT extraction
│   ├── chunking.py          # Fixed-size and paragraph chunking
│   └── service.py           # DocumentIndexer
├── rag/
│   ├── embeddings.py        # Model-based embeddings
│   ├── vector_store.py      # Qdrant operations
│   ├── generation.py        # Model prompts and response validation
│   └── retrieval.py         # Search and committed document verification
├── chat/
│   ├── memory.py            # Redis conversation state
│   └── service.py           # ChatService coordinates RAG and booking
├── booking/
│   ├── models.py            # Drafts, field validation, and booking reviews
│   ├── time.py              # Date and time parsing
│   └── service.py           # Confirmation, cancellation, and persistence
└── schemas.py               # API request and response models
scripts/
└── check_services.py         # Storage connectivity checks
tests/                       # Unit, API, and integration tests
pyproject.toml               # Dependencies and development tool settings
docker-compose.yml           # PostgreSQL, Redis, and Qdrant
```

## How the flow works

- **Ingestion.** The API extracts text with PyPDF or the UTF-8 decoder, embeds batches, and upserts vectors and chunk text into Qdrant. PostgreSQL commits document metadata after vector writes succeed. Each embedding provider/model combination has its own collection. After changing models, ingest the documents for the new collection.
- **Document answers.** The app rewrites follow-ups into standalone questions before embedding them, searches Qdrant, and checks hits against committed document metadata. The generation prompt treats excerpts as untrusted reference text. Python resolves the model's numbered citations to actual chunks. `RAG_TOP_K` and `RAG_MIN_SCORE` default to 4 excerpts and 0.3 cosine similarity.
- **Conversation and booking.** Redis holds per-session turns and the pending draft. By default it keeps eight completed turns and renews a 24-hour expiry on each save. The model extracts booking fields into a structured JSON response. If validation fails, the app retries once with the expected JSON schema. A second invalid response produces an HTTP 503 without advancing the conversation. Python validates extracted fields, requests AM/PM or a 24-hour time when needed, and controls confirmation. The draft UUID serves as the SQL booking's primary key. PostgreSQL stores the interview date and time separately, exactly as reviewed. Relative dates and past-time checks use the server?s local clock.

## Run the tests and static checks

The `dev` dependency group and tool settings are defined in `pyproject.toml`. Ruff checks imports, common Python errors, and formatting. Mypy checks the application and service scripts.

```powershell
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
.\.venv\Scripts\python.exe -m mypy
```

```powershell
.\.venv\Scripts\python.exe -m pytest -q -rs
```

The default run uses simulated model responses. Tests that need services skip until their test URLs are set **in the shell**. To include them, point the following values at a test stack. The database user needs permission to create schemas. Replace the DSN placeholder with your URL-encoded database password.

```powershell
$env:TEST_DATABASE_URL = 'postgresql://rag:<url-encoded-password>@127.0.0.1:55432/rag'
$env:TEST_REDIS_URL = 'redis://127.0.0.1:6379/0'
$env:TEST_QDRANT_URL = 'http://127.0.0.1:6333'
.\.venv\Scripts\python.exe -m pytest -q -rs
```

With all three service URLs set, the suite also runs the reviewer walkthrough with scripted model responses and verifies that repeated confirmation leaves one SQL row. The test cleans up its schema, collection, and session. The suite includes a regression check for recovery from incorrectly structured booking JSON.

To repeat the walkthrough over HTTP with real models, start the API against a disposable stack and run the commands below. This opt-in test makes provider requests and creates one synthetic document, chat session, and confirmed booking through the two public endpoints.

```powershell
$env:TEST_API_URL = 'http://127.0.0.1:8000'
.\.venv\Scripts\python.exe -m pytest -q tests/test_reviewer_flow.py::test_reviewer_journey_over_http
```

## If a request fails

| Result | What to check |
| --- | --- |
| `422` on upload | Check the extension, UTF-8 encoding or extractable PDF text, and chunk settings. Scanned PDFs need a text layer. |
| `409` on chat | Two requests may have used the same session revision. Read the latest reply before continuing. |
| `503` | Read the response's `detail`. Run `python -m scripts.check_services` with the project interpreter for storage connectivity and `python -m app.db.database` for missing tables. For provider failures, check the base URL, model IDs, credentials, and quota. |

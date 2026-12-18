"""Set TEST_API_URL to run against a disposable, running API with configured models."""

import asyncio
import json
import os
import re
from datetime import date, timedelta
from uuid import UUID, uuid4

import asyncpg
import httpx
import pytest
from fastapi.testclient import TestClient
from redis import Redis
from sqlalchemy.engine import make_url

from app.db.database import initialize_schema
from app.main import app


def test_reviewer_journey_over_http():
    url = os.getenv("TEST_API_URL")
    if not url:
        pytest.skip("Set TEST_API_URL to run the live reviewer walkthrough.")

    with httpx.Client(base_url=url.rstrip("/"), timeout=150) as api:
        reviewer_journey(api, uuid4().hex[:12])


def reviewer_journey(api, tag: str):
    session = f"review-{tag}"
    event = f"Larkspur workshop {tag}"
    filename = f"guide-{tag}.txt"
    room = str(100 + int(tag[:4], 16) % 900)
    guide = f"Mira Vale leads the {event}. The {event} takes place in Room {room}."

    def chat(message: str) -> dict:
        response = api.post(
            "/api/chat", json={"session_id": session, "message": message}
        )
        assert response.status_code == 200, response.text
        return response.json()

    uploaded = api.post(
        "/api/documents/ingest",
        files={"file": (filename, guide.encode(), "text/plain")},
        data={"strategy": "paragraph"},
    )
    assert uploaded.status_code == 200, uploaded.text
    body = uploaded.json()
    doc_id = str(UUID(body["document_id"]))
    assert body == {
        "document_id": doc_id,
        "strategy": "paragraph",
        "chunk_count": 1,
        "status": "indexed",
    }
    source = {"document_id": doc_id, "filename": filename, "chunk_index": 0}

    first = chat(f"Who leads the {event}?")
    assert source in first["sources"] and "mira vale" in first["answer"].lower()
    followup = chat("In which room does it take place?")
    assert source in followup["sources"] and room in followup["answer"]

    day = (date.today() + timedelta(days=30)).isoformat()
    collecting = chat(
        "I'd like to book an interview. My name is Rowan Example and my email is rowan@example.org."
    )
    assert collecting["booking_status"] == "collecting"
    review = chat(f"I would like {day} at 4 PM in UTC+05:30.")
    assert review["booking_status"] == "awaiting_confirmation"
    assert all(
        field in review["answer"]
        for field in (day, "16:00", "+05:30", "rowan@example.org")
    )
    booked = chat("confirm")
    assert booked["booking_status"] == "confirmed"
    assert chat("confirm") == booked


def scripted_model(request: httpx.Request) -> httpx.Response:
    data = json.loads(request.content)
    if request.url.path.endswith("/embeddings"):
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": i, "embedding": [1.0, 0.0]}
                    for i in range(len(data["input"]))
                ]
            },
        )
    prompt = json.loads(data["messages"][1]["content"])
    if "pending_booking" in prompt:
        message = prompt["message"]
        if "rowan@example.org" in message:
            result = {
                "intent": "booking",
                "fields": {
                    "candidate_name": "Rowan Example",
                    "email": "rowan@example.org",
                },
            }
        elif prompt["pending_booking"] is not None:
            day = re.search(r"\d{4}-\d{2}-\d{2}", message).group()
            result = {
                "intent": "booking",
                "fields": {
                    "interview_date": day,
                    "interview_time": "4 PM",
                    "timezone": "UTC+05:30",
                },
            }
        else:
            result = {"intent": "document"}
    elif "history" in prompt:
        subject = (
            prompt["history"][-1]["standalone_question"]
            .removeprefix("Who leads the ")
            .rstrip("?")
        )
        result = {
            "standalone_question": f"In which room does the {subject} take place?"
        }
    else:
        excerpt = prompt["excerpts"][0]
        text = excerpt["text"]
        answer = (
            text.split(" leads ")[0]
            if prompt["question"].startswith("Who leads")
            else text.split("takes place in ")[-1]
        )
        result = {"answer": answer, "sources": [excerpt["number"]]}
    return httpx.Response(
        200, json={"choices": [{"message": {"content": json.dumps(result)}}]}
    )


def test_reviewer_journey_with_scripted_model(monkeypatch):
    database, redis_url, qdrant = (
        os.getenv(key)
        for key in ("TEST_DATABASE_URL", "TEST_REDIS_URL", "TEST_QDRANT_URL")
    )
    if not (database and redis_url and qdrant):
        pytest.skip(
            "Set the three test service URLs for the scripted reviewer walkthrough."
        )

    tag = uuid4().hex
    schema = f"review_{tag}"
    session = f"review-{tag}"
    dsn = make_url(database).update_query_dict({"search_path": schema})
    for name, value in {
        "DATABASE_URL": dsn.render_as_string(hide_password=False),
        "REDIS_URL": redis_url,
        "QDRANT_URL": qdrant,
        "QDRANT_COLLECTION_PREFIX": schema,
        "MODEL_BASE_URL": "http://review-model.invalid/v1",
        "MODEL_API_KEY": "",
        "CHAT_MODEL": "fixture",
        "EMBEDDING_MODEL": "fixture",
        "RAG_MIN_SCORE": "0.3",
    }.items():
        monkeypatch.setenv(name, value)

    transport_request = httpx.AsyncHTTPTransport.handle_async_request

    async def dispatch(transport, request):
        if request.url.host == "review-model.invalid":
            return scripted_model(request)
        return await transport_request(transport, request)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", dispatch)

    async def run_sql(sql: str, *args):
        connection = await asyncpg.connect(database)
        try:
            return await connection.fetchval(sql, *args)
        finally:
            await connection.close()

    asyncio.run(run_sql(f"CREATE SCHEMA {schema}"))
    try:
        with TestClient(app) as api:
            api.portal.call(initialize_schema, app.state.indexer.database)
            try:
                reviewer_journey(api, tag)
                assert (
                    asyncio.run(
                        run_sql(
                            f"SELECT count(*) FROM {schema}.interview_bookings WHERE session_id=$1",
                            session,
                        )
                    )
                    == 1
                )
            finally:
                collection = httpx.delete(app.state.indexer.store.url)
                if collection.status_code != 404:
                    collection.raise_for_status()
    finally:
        try:
            with Redis.from_url(redis_url) as client:
                client.delete(f"rag:history:{session}")
        finally:
            asyncio.run(run_sql(f"DROP SCHEMA {schema} CASCADE"))

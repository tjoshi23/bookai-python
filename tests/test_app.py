import pytest
from unittest.mock import patch

@pytest.fixture
def client():
    from app import app
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c

def test_ingest_returns_202(client):
    with patch("app.ingest_document", return_value={"status": "ready", "book_id": 1}):
        res = client.post("/ingest", json={"file_path": "/tmp/test.pdf", "user_id": 1, "book_id": 1})
    assert res.status_code == 200
    assert res.json["status"] == "ready"

def test_query_returns_answer(client):
    with patch("app.query_document", return_value={"answer": "42"}):
        res = client.post("/query", json={
            "question": "What is the answer?",
            "user_id": 1,
            "book_id": 1,
            "history": []
        })
    assert res.status_code == 200
    assert res.json["answer"] == "42"

def test_delete_book(client):
    with patch("app.delete_collection"):
        res = client.delete("/books/1", json={"user_id": 1})
    assert res.status_code == 200
    assert res.json["status"] == "deleted"

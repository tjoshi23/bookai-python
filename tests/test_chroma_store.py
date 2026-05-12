import pytest
import tempfile
import os

def test_collection_name():
    from services.chroma_store import collection_name
    assert collection_name(1, 42) == "user_1_book_42"

def test_get_or_create_collection_returns_collection(tmp_path, monkeypatch):
    monkeypatch.setenv("CHROMA_PATH", str(tmp_path))
    # reset singleton so it uses the new path
    import services.chroma_store as cs
    cs._client = None

    from services.chroma_store import get_or_create_collection
    col = get_or_create_collection(1, 42)
    assert col is not None
    assert col.name == "user_1_book_42"

def test_delete_collection(tmp_path, monkeypatch):
    monkeypatch.setenv("CHROMA_PATH", str(tmp_path))
    import services.chroma_store as cs
    cs._client = None

    from services.chroma_store import get_or_create_collection, delete_collection, get_client
    get_or_create_collection(1, 99)
    delete_collection(1, 99)
    remaining = [c.name for c in get_client().list_collections()]
    assert "user_1_book_99" not in remaining

import chromadb
import os

_client = None

def get_client():
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=os.getenv("CHROMA_PATH", "./chroma_db"))
    return _client

def collection_name(user_id, book_id):
    return f"user_{user_id}_book_{book_id}"

def get_or_create_collection(user_id, book_id):
    return get_client().get_or_create_collection(
        name=collection_name(user_id, book_id),
        metadata={"hnsw:space": "cosine"}
    )

def delete_collection(user_id, book_id):
    get_client().delete_collection(collection_name(user_id, book_id))

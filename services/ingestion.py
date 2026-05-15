import os
import shutil
import tempfile
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.core import StorageContext
from config import OPENAI_API_KEY
from services.chroma_store import get_or_create_collection

def ingest_document(file_path, user_id, book_id, filename):
    collection = get_or_create_collection(user_id, book_id)

    ext = os.path.splitext(filename)[1].lower() or ".pdf"
    tmp_dir = tempfile.mkdtemp()
    tmp_path = os.path.join(tmp_dir, f"book{ext}")
    shutil.copy2(file_path, tmp_path)

    try:
        documents = SimpleDirectoryReader(input_files=[tmp_path]).load_data()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    splitter = SentenceSplitter(chunk_size=512, chunk_overlap=50)
    embed_model = OpenAIEmbedding(model="text-embedding-3-small", api_key=OPENAI_API_KEY)
    vector_store = ChromaVectorStore(chroma_collection=collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
        embed_model=embed_model,
        transformations=[splitter]
    )

    return {"status": "ready", "book_id": book_id}

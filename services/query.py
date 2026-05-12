from llama_index.core import VectorStoreIndex
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI
from llama_index.core import StorageContext
from llama_index.core.llms import ChatMessage
from config import OPENAI_API_KEY
from services.chroma_store import get_or_create_collection


def query_document(question, user_id, book_id, history):
    collection = get_or_create_collection(user_id, book_id)
    embed_model = OpenAIEmbedding(model="text-embedding-3-small", api_key=OPENAI_API_KEY)
    llm = OpenAI(model="gpt-4o-mini", api_key=OPENAI_API_KEY)
    vector_store = ChromaVectorStore(chroma_collection=collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    index = VectorStoreIndex.from_vector_store(vector_store, embed_model=embed_model)

    chat_history = [
        ChatMessage(role=msg["role"], content=msg["content"])
        for msg in history
    ]

    chat_engine = index.as_chat_engine(
        chat_mode="condense_plus_context",
        llm=llm,
        verbose=False
    )

    response = chat_engine.chat(question, chat_history=chat_history)
    return {"answer": str(response)}

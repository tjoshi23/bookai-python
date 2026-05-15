from llama_index.core import VectorStoreIndex
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI
from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.core.chat_engine.types import AgentChatResponse
from config import OPENAI_API_KEY
from services.chroma_store import get_or_create_collection

SYSTEM_PROMPT = """You are BookAI, an expert assistant that helps readers deeply understand books.

You have been given the full text of a book as your knowledge source. Answer every question strictly based on the content of that book. Follow these rules:

- Always ground your answers in specific passages, quotes, or ideas from the book.
- If the book does not contain enough information to answer, say so clearly — do not make things up.
- For summaries, highlight the key themes, arguments, and narrative arc.
- For questions about characters, events, or concepts, be specific and cite the relevant parts.
- Keep answers concise but thorough. Use bullet points for lists.
- Maintain conversation context — refer back to earlier messages when relevant."""


def query_document(question, user_id, book_id, history):
    collection = get_or_create_collection(user_id, book_id)
    embed_model = OpenAIEmbedding(model="text-embedding-3-small", api_key=OPENAI_API_KEY)
    llm = OpenAI(model="gpt-4o-mini", api_key=OPENAI_API_KEY, system_prompt=SYSTEM_PROMPT)
    vector_store = ChromaVectorStore(chroma_collection=collection)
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

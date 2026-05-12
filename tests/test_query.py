from unittest.mock import patch, MagicMock

def test_query_document_returns_answer():
    mock_engine = MagicMock()
    mock_engine.chat.return_value = MagicMock(__str__=lambda self: "The theme is perseverance.")
    mock_index = MagicMock()
    mock_index.as_chat_engine.return_value = mock_engine

    with patch("services.query.get_or_create_collection") as mock_col, \
         patch("services.query.VectorStoreIndex") as mock_vi, \
         patch("services.query.OpenAIEmbedding"), \
         patch("services.query.OpenAI"), \
         patch("services.query.ChromaVectorStore"), \
         patch("services.query.StorageContext"):

        mock_col.return_value = MagicMock()
        mock_vi.from_vector_store.return_value = mock_index

        from services.query import query_document
        result = query_document(
            question="What is the main theme?",
            user_id=1,
            book_id=42,
            history=[{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi"}]
        )

    assert result["answer"] == "The theme is perseverance."
    mock_engine.chat.assert_called_once()

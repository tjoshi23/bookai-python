import pytest
from unittest.mock import patch, MagicMock

def test_ingest_document_calls_chroma_and_returns_ready(tmp_path):
    # create a small test text file
    test_file = tmp_path / "test.txt"
    test_file.write_text("The quick brown fox jumps over the lazy dog. " * 20)

    with patch("services.ingestion.OpenAIEmbedding") as mock_embed, \
         patch("services.ingestion.get_or_create_collection") as mock_col, \
         patch("services.ingestion.VectorStoreIndex") as mock_vsi:

        mock_embed.return_value = MagicMock()
        mock_col.return_value = MagicMock()
        mock_vsi.from_documents.return_value = MagicMock()

        from services.ingestion import ingest_document
        result = ingest_document(str(test_file), user_id=1, book_id=42)

    assert result["status"] == "ready"
    assert result["book_id"] == 42
    mock_col.assert_called_once_with(1, 42)

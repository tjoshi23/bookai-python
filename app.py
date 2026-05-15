from flask import Flask, request, jsonify
from services.ingestion import ingest_document
from services.query import query_document
from services.chroma_store import delete_collection

app = Flask(__name__)

@app.post("/ingest")
def ingest():
    data = request.json
    result = ingest_document(data["file_path"], data["user_id"], data["book_id"], data["filename"])
    return jsonify(result), 200

@app.post("/query")
def query():
    data = request.json
    result = query_document(
        data["question"],
        data["user_id"],
        data["book_id"],
        data.get("history", [])
    )
    return jsonify(result), 200

@app.delete("/books/<int:book_id>")
def delete_book(book_id):
    data = request.json
    delete_collection(data["user_id"], book_id)
    return jsonify({"status": "deleted"}), 200

if __name__ == "__main__":
    app.run(port=5000, debug=True)

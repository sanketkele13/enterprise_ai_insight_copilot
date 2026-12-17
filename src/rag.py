from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Callable, Any

import requests


COLLECTION_NAME = "enterprise_ai_documents"
MAX_PDF_BYTES = 25 * 1024 * 1024
MAX_PDF_PAGES = 200
MAX_CHUNKS_PER_PDF = 500


def get_vector_collection(persist_directory: str | Path):
    """Create or open the local ChromaDB collection used by the RAG feature."""
    try:
        import chromadb
    except ImportError as exc:
        raise RuntimeError(
            "ChromaDB is not installed. Run: pip install -r requirements.txt"
        ) from exc

    persist_path = Path(persist_directory)
    persist_path.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(persist_path))
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def _extract_pdf_pages(pdf_bytes: bytes) -> list[tuple[int, str]]:
    """Extract selectable text from a PDF while preserving 1-based page numbers."""
    if not pdf_bytes:
        raise ValueError("The uploaded PDF is empty.")
    if len(pdf_bytes) > MAX_PDF_BYTES:
        raise ValueError("The PDF is larger than 25 MB. Please upload a smaller file.")

    try:
        import pymupdf
    except ImportError as exc:
        raise RuntimeError(
            "PyMuPDF is not installed. Run: pip install -r requirements.txt"
        ) from exc

    try:
        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as document:
            if document.is_encrypted:
                raise ValueError("This PDF is password-protected. Upload an unlocked PDF.")
            if document.page_count > MAX_PDF_PAGES:
                raise ValueError(
                    f"This PDF has {document.page_count} pages. The current limit is "
                    f"{MAX_PDF_PAGES} pages per upload."
                )

            pages: list[tuple[int, str]] = []
            for page_index, page in enumerate(document, start=1):
                text = page.get_text("text", sort=True)
                text = " ".join(text.replace("\x00", " ").split())
                if text:
                    pages.append((page_index, text))
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Could not read this PDF: {exc}") from exc

    if not pages:
        raise ValueError(
            "No selectable text was found in this PDF. It may be a scanned image. "
            "This starter version does not include OCR; try a text-based PDF."
        )
    return pages


def _split_text(text: str, chunk_size: int = 1000, overlap: int = 150) -> list[str]:
    """Split one page into overlapping character chunks without crossing pages."""
    if chunk_size < 300:
        raise ValueError("Chunk size must be at least 300 characters.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Chunk overlap must be non-negative and smaller than chunk size.")

    chunks: list[str] = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + chunk_size, text_length)
        if end < text_length:
            boundary = text.rfind(" ", start + int(chunk_size * 0.55), end)
            if boundary > start:
                end = boundary

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_length:
            break
        start = max(end - overlap, start + 1)

    return chunks


def _ollama_embedding(
    text: str,
    model_name: str,
    base_url: str,
    timeout_seconds: int = 240,
) -> list[float]:
    """Use Ollama's legacy embeddings endpoint for compatibility with older Ollama versions."""
    url = base_url.rstrip("/") + "/api/embeddings"
    try:
        response = requests.post(
            url,
            json={"model": model_name, "prompt": text},
            timeout=(5, timeout_seconds),
        )
        response.raise_for_status()
        payload = response.json()
        embedding = payload.get("embedding")
        if not isinstance(embedding, list) or not embedding:
            raise RuntimeError("Ollama returned an empty or invalid embedding.")
        return [float(value) for value in embedding]
    except requests.exceptions.ConnectionError as exc:
        raise RuntimeError(
            f"Could not connect to Ollama at {url}. Make sure Ollama is running."
        ) from exc
    except requests.exceptions.Timeout as exc:
        raise RuntimeError(
            "Ollama took too long to create an embedding. Try a smaller PDF."
        ) from exc
    except requests.exceptions.HTTPError as exc:
        detail = response.text[:400]
        raise RuntimeError(
            f"Ollama embedding request failed ({response.status_code}): {detail}. "
            f"Check that '{model_name}' appears in `ollama list`."
        ) from exc
    except (ValueError, TypeError, KeyError) as exc:
        raise RuntimeError("Ollama returned an unexpected embedding response.") from exc


def index_pdf_bytes(
    collection: Any,
    pdf_bytes: bytes,
    filename: str,
    embedding_model: str = "nomic-embed-text",
    base_url: str = "http://localhost:11434",
    chunk_size: int = 1000,
    overlap: int = 150,
    progress_callback: Callable[[int, int], None] | None = None,
) -> dict[str, int | str]:
    """Extract, chunk, embed, and store one PDF. Re-uploading replaces its old chunks."""
    if not filename.lower().endswith(".pdf"):
        raise ValueError("Only PDF files are supported in this milestone.")
    if not embedding_model.strip():
        raise ValueError("Enter an Ollama embedding model name.")

    document_id = hashlib.sha256(pdf_bytes).hexdigest()
    pages = _extract_pdf_pages(pdf_bytes)

    chunks: list[dict[str, int | str]] = []
    for page_number, page_text in pages:
        for chunk_index, chunk_text in enumerate(
            _split_text(page_text, chunk_size=chunk_size, overlap=overlap)
        ):
            chunks.append(
                {
                    "text": chunk_text,
                    "page": page_number,
                    "chunk_index": chunk_index,
                }
            )

    if not chunks:
        raise ValueError("No usable text chunks were found in this PDF.")
    if len(chunks) > MAX_CHUNKS_PER_PDF:
        raise ValueError(
            f"This PDF creates {len(chunks)} chunks. The current limit is "
            f"{MAX_CHUNKS_PER_PDF} chunks per PDF. Try a shorter PDF."
        )

    embeddings: list[list[float]] = []
    total = len(chunks)
    for index, chunk in enumerate(chunks, start=1):
        vector = _ollama_embedding(
            str(chunk["text"]), embedding_model.strip(), base_url
        )
        embeddings.append(vector)
        if progress_callback:
            progress_callback(index, total)

    # Replace previous content for the same filename and exact file bytes.
    # This prevents stale chunks when a user uploads a revised PDF under the same name.
    source_name = Path(filename).name
    collection.delete(where={"source": source_name})
    collection.delete(where={"document_id": document_id})

    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict[str, str | int]] = []
    for index, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
        ids.append(f"{document_id}-{index}")
        documents.append(str(chunk["text"]))
        metadatas.append(
            {
                "document_id": document_id,
                "source": source_name,
                "page": int(chunk["page"]),
                "chunk_index": int(chunk["chunk_index"]),
                "embedding_model": embedding_model.strip(),
            }
        )

    # Add in moderate batches so large PDFs do not create a single oversized request.
    batch_size = 64
    for start in range(0, len(ids), batch_size):
        stop = start + batch_size
        collection.add(
            ids=ids[start:stop],
            documents=documents[start:stop],
            metadatas=metadatas[start:stop],
            embeddings=embeddings[start:stop],
        )

    return {
        "filename": Path(filename).name,
        "pages_with_text": len(pages),
        "chunks_indexed": len(chunks),
    }


def retrieve_passages(
    collection: Any,
    question: str,
    embedding_model: str = "nomic-embed-text",
    base_url: str = "http://localhost:11434",
    top_k: int = 4,
) -> list[dict[str, Any]]:
    """Retrieve the most semantically similar chunks for a user question."""
    question = question.strip()
    if not question:
        raise ValueError("Enter a question about your indexed documents.")
    if collection.count() == 0:
        return []

    # All vectors in a Chroma collection must use the same embedding model/dimension.
    existing = collection.get(limit=1, include=["metadatas"])
    existing_metadata = (existing.get("metadatas") or [None])[0]
    indexed_model = existing_metadata.get("embedding_model") if existing_metadata else None
    if indexed_model and indexed_model != embedding_model:
        raise RuntimeError(
            f"This collection was indexed with '{indexed_model}', but the sidebar currently "
            f"selects '{embedding_model}'. Keep the same embedding model, or remove the "
            "local storage/chroma folder and re-index the PDFs."
        )

    query_embedding = _ollama_embedding(question, embedding_model, base_url)
    result = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(max(1, top_k), collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    documents = (result.get("documents") or [[]])[0]
    metadatas = (result.get("metadatas") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]

    passages: list[dict[str, Any]] = []
    for document, metadata, distance in zip(documents, metadatas, distances):
        passages.append(
            {
                "text": document,
                "source": metadata.get("source", "Unknown document"),
                "page": metadata.get("page", "?"),
                "distance": float(distance),
            }
        )
    return passages


def list_indexed_documents(collection: Any) -> list[dict[str, int | str]]:
    """Return unique source documents and the number of indexed chunks for each."""
    if collection.count() == 0:
        return []

    result = collection.get(include=["metadatas"])
    grouped: dict[str, int] = {}
    for metadata in result.get("metadatas") or []:
        if not metadata:
            continue
        source = str(metadata.get("source", "Unknown document"))
        grouped[source] = grouped.get(source, 0) + 1

    return [
        {"Document": source, "Indexed chunks": count}
        for source, count in sorted(grouped.items())
    ]

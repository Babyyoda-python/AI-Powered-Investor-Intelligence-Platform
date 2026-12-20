import os

from fastapi import APIRouter, File, UploadFile

from guardrails.uploads import save_pdf_upload
from ingestion.ingest_documents import ingest_document
from llm.embeddings import get_embeddings
from vectorstore.azure_ai_search import AzureAISearchVectorStore

router = APIRouter()

UPLOAD_DIR = "data/raw_pdfs"


@router.post("/upload")
def upload_document(
    file: UploadFile = File(...)
):
    # Plain def: FastAPI runs it in a worker thread, so the long-running
    # ingestion does not block other requests.

    # Input guardrails (layer 7): PDF signature, size limit and a safe
    # <year>_<Company>.pdf name inside UPLOAD_DIR. Rejections return 400/413.
    file_path = save_pdf_upload(file.file, file.filename, UPLOAD_DIR)

    # Embeddings with the Redis embedding cache (layer 4)
    embeddings = get_embeddings()

    vector_store = AzureAISearchVectorStore(
        endpoint=os.getenv("AZURE_SEARCH_ENDPOINT"),
        api_key=os.getenv("AZURE_SEARCH_API_KEY"),
        index_name=os.getenv("AZURE_SEARCH_INDEX_NAME")
    )

    # The file is fully written and closed before ingestion reads it.
    ingest_document(
        pdf_path=str(file_path),
        embeddings=embeddings,
        vector_store=vector_store
    )

    return {
        "message": "Document uploaded successfully",
        "file_name": file_path.name
    }

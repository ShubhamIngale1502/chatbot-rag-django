import os
import json
from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods
from django.conf import settings
from django.contrib.staticfiles import finders

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .models import Document, Chunk
from .rag import vectorestore_from_chunks, ask_question_rag

# Global store for RAG sessions (simple demo; use DB in production)
VECTOR_STORES = {}

def index(request):
    template_name = "chatboatapp/index.html"
    documents = Document.objects.all().order_by("-uploaded_at")
    return render(request, template_name, {"documents": documents})


@csrf_exempt
@require_http_methods(["POST"])
def upload_document(request):
    if "file" not in request.FILES:
        return JsonResponse({"error": "No file provided"}, status=400)

    doc_file = request.FILES["file"]
    title = doc_file.name

    db_document = Document.objects.create(title=title, file=doc_file)

    # Load and split document
    file_path = os.path.join(settings.MEDIA_ROOT, db_document.file.name)

    # Ensure MEDIA_ROOT exists
    if not os.path.exists(settings.MEDIA_ROOT):
        os.makedirs(settings.MEDIA_ROOT)

    with open(file_path, "wb") as f:
        for chunk in doc_file.chunks():
            f.write(chunk)

    # Load text
    if doc_file.name.endswith(".pdf"):
        loader = PyPDFLoader(file_path)
    else:
        # Handle text
        with open(file_path, "r", encoding="utf‑8") as f:
            raw_text = f.read()
        loader = None
        raw_docs = [{"text": raw_text, "source": title}]

    if loader:
        raw_docs = loader.load()
        for raw_doc in raw_docs:
            raw_doc.metadata["source"] = title

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    docs = text_splitter.split_documents(raw_docs)

    # Create chunks in DB
    chunks_data = []
    for doc in docs:
        Chunk.objects.create(
            documents=db_document,                    
            content=doc.page_content,
            embedding=b""
            # embedding: store bytes later with pgvector/FAISS
        )
        chunks_data.append({
            "text": doc.page_content,
            "metadata": doc.metadata
        })

    # Update vector store
    vectorstore = vectorestore_from_chunks(chunks_data)
    VECTOR_STORES[str(doc.id)] = vectorstore

    return JsonResponse({
        "success": True,
        "document_id": doc.id,
        "num_chunks": len(chunks_data),
    })


@csrf_exempt
@require_http_methods(["POST"])
def ask_question(request):
    try:
        data = json.loads(request.body)
        doc_id = data.get("document_id")
        question = data.get("question")

        if not doc_id or not question:
            return JsonResponse({"error": "Missing document_id or question"}, status=400)

        vectorstore = VECTOR_STORES.get(str(doc_id))
        if not vectorstore:
            return JsonResponse({"error": "Document not indexed yet"}, status=404)

        answer = ask_question_rag(question, vectorstore)
        return JsonResponse({"answer": answer})

    except Exception as e:
        return JsonResponse({"error": str(e)}, status=500)
"""
FastAPI-Router für das GraphRAG-System.

Dieses Modul definiert alle API-Endpunkte für PDF-Upload, Ingestion,
Frage-Antwort-Verarbeitung und Status-Abfragen.
"""
import asyncio
import json
import base64
import io
from fastapi import APIRouter, Request, File, UploadFile, HTTPException
from langchain.schema import AIMessage

from fastapi.responses import StreamingResponse, JSONResponse
from services.graph import build_langgraph_pipeline
from services.setup_data import delete_from_vectorstore, ingest
from config.init_things import get_neo4j_graph
from pdf2image import convert_from_bytes
from opentelemetry import trace

import logging
logger = logging.getLogger("qa-api")

tracer = trace.get_tracer("qa-api")

router = APIRouter(prefix="/verification")

graph = build_langgraph_pipeline()

REQUEST_SEMAPHORE = asyncio.Semaphore(1)

logger.info("Pipeline ready.")

INITIAL_STATE = {
    "generation": AIMessage(content=""),
    "max_retries": 2,
    "answers": 0,
    "loop_step": 0,
    "documents": [],
    "count": 0,
    "hallucination_check": [],
    "hallucination_details": {},
    "missing_aspects": [],
    "language": " ",
    "has_rephrased": False,
    "chat_id": ""
}
@router.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    """
    Lädt ein PDF hoch und speichert es in Neo4j.

    Das PDF wird als Base64 kodiert und in einem `Document`-Knoten gespeichert.
    Setzt auch einen `uploaded_at` Zeitstempel.

    Returns:
        dict: {"status": "uploaded", "filename": <filename>}
    Raises:
        HTTPException: 500 wenn Upload oder Speicherung fehlschlägt.
    """
    try:
        content = await file.read()
        data_uri = "data:application/pdf;base64," + base64.b64encode(content).decode("utf-8")
        filename = file.filename

        graph = get_neo4j_graph()
        graph.query(
            """
            MERGE (d:Document {name: $filename})
            SET d.pdf_base64 = $data_uri,
                d.uploaded_at = timestamp()
            """,
            {"filename": filename, "data_uri": data_uri}
        )

        logger.info(f"Uploaded and stored {filename} in Neo4j")
        return {"status": "uploaded", "filename": filename}
    except Exception as e:
        logger.exception(f"Failed to upload PDF: {e}")
        raise HTTPException(status_code=500, detail="Upload failed")
    
@router.get("/pdfs")
def list_pdfs():
    """
    Listet alle in Neo4j gespeicherten PDFs auf.

    Returns:
        dict: {"files": [<filename1>, <filename2>, ...]}
    """

    graph = get_neo4j_graph()
    result = graph.query("MATCH (d:Document) WHERE d.pdf_base64 IS NOT NULL RETURN d.name AS name ORDER BY coalesce(d.uploaded_at, 0) DESC")
    return {"files": [r["name"] for r in result]}

@router.get("/pdf/{filename}")
def get_pdf(filename: str):
    """
    Ruft ein gespeichertes PDF aus Neo4j ab.

    Args:
        filename: Der Name der PDF-Datei.

    Returns:
        StreamingResponse: PDF-Datei-Stream mit `application/pdf` MIME-Typ.
    Raises:
        HTTPException: 404 wenn kein PDF gefunden wurde.
                       500 wenn Dekodierung oder Streaming fehlschlägt.
    """

    graph = get_neo4j_graph()
    result = graph.query("MATCH (d:Document {name: $filename}) RETURN d.pdf_base64 AS data", {"filename": filename})
    
    if not result or not result[0].get("data"):
        raise HTTPException(status_code=404, detail="PDF not found in DB")

    try:
        base64_data = result[0]["data"].split(",")[-1]
        pdf_bytes = base64.b64decode(base64_data)
        buffer = io.BytesIO(pdf_bytes)
        return StreamingResponse(buffer, media_type="application/pdf", headers={"Content-Disposition": f"inline; filename={filename}"})
    except Exception as e:
        logger.exception(f"Failed to decode PDF for {filename}: {e}")
        raise HTTPException(status_code=500, detail="Could not serve PDF")

@router.get("/pdf-preview/{filename}")
async def get_pdf_preview(filename: str):
    """
    Generiert eine PNG-Vorschau (erste Seite) eines gespeicherten PDFs.

    Args:
        filename: Der Name der PDF-Datei.

    Returns:
        StreamingResponse: PNG-Bild der ersten Seite.
    Raises:
        HTTPException: 404 wenn kein PDF gefunden wurde.
                       500 wenn Konvertierung fehlschlägt.
    """

    graph = get_neo4j_graph()
    result = graph.query("MATCH (d:Document {name: $filename}) RETURN d.pdf_base64 AS data", {"filename": filename})

    if not result or not result[0].get("data"):
        raise HTTPException(status_code=404, detail="PDF not found in DB")

    try:
        base64_data = result[0]["data"].split(",")[-1]
        pdf_bytes = base64.b64decode(base64_data)
        images = await asyncio.to_thread(
            convert_from_bytes, pdf_bytes, dpi=150, first_page=1, last_page=1
        )
        buf = io.BytesIO()
        images[0].save(buf, format="PNG")
        buf.seek(0)
        return StreamingResponse(buf, media_type="image/png", headers={"Content-Disposition": f"inline; filename={filename}.png"})
    except Exception as e:
        logger.error(f"Preview generation failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
    
@router.delete("/pdf/{filename}")
async def delete_pdf(filename: str):
    """
    Löscht ein PDF und seine zugehörigen Embeddings aus dem Vector Store.

    Args:
        filename: Der Name der PDF-Datei.

    Returns:
        JSONResponse: {"status": "deleted", "filename": <filename>}
    Raises:
        HTTPException: 500 wenn Löschung fehlschlägt.
    """

    logger.info(f"Attempting to delete PDF and preview: {filename}")
    try:
        await delete_from_vectorstore(filename)
        return JSONResponse({"status": "deleted", "filename": filename}, status_code=200)
    except Exception as e:
        logger.error(f"Delete failed for {filename}: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/stream")
async def stream_question(request: Request, question: str, language: str, chat_id: str):
    """
    Führt einen RAG-Workflow für eine gegebene Benutzerfrage aus und streamt die Ergebnisse.

    Initialisiert Pipeline-Zustand (Chat-ID, Sprache, Frage).
    Streamt Events (`data:`) über Server-Sent Events (SSE).
    Unterstützte Graph-Knoten umfassen: generate, check_hallucination, grade_answer.

    Args:
        question: Die Benutzerfrage.
        language: Zielsprache für die Antwort.
        chat_id: Session- oder Chat-ID.

    Returns:
        StreamingResponse: SSE-Stream mit JSON-Payloads
                           (Antworten, Scores, Status-Updates).
    """

    logger.info(f"Streaming initiated for question: {question} in {language}")
    
    async def stream():
        async with REQUEST_SEMAPHORE:
            logger.info(f"[API] Processing question for chat_id={chat_id}, question={question[:100]}...")
            with tracer.start_as_current_span("rag_request") as root_span:
                root_span.set_attribute("rag.question", question)
                root_span.set_attribute("rag.language", language)
                root_span.set_attribute("rag.chat_id", chat_id)
                
                from services.Observability.utils_trace import current_trace_id_hex
                trace_id = current_trace_id_hex()
                
                state = {
                    **INITIAL_STATE, 
                    "question": question, 
                    "language": language, 
                    "chat_id": chat_id,
                    "trace_id": trace_id
                }
                yield f"data: {json.dumps({'status': 'processing', 'trace_id': trace_id})}\n\n"

                try:
                    async for msg, metadata in graph.astream(state, stream_mode="messages"):
                        langgraph_node = metadata.get("langgraph_node", "")
                        content = msg.content if hasattr(msg, "content") else str(msg)
                        logger.debug(f"LangGraph node: {langgraph_node} | Content: {content}")

                        try:
                            parsed = json.loads(content)
                        except Exception:
                            parsed = {}

                        if langgraph_node == "generate":
                            try:
                                parsed_answers = json.loads(content)
                                if isinstance(parsed_answers, dict):
                                    payload = {
                                        "answer": parsed_answers.get("hybrid", {}).get("answer", content),
                                        "vector_answer": parsed_answers.get("vector", {}).get("answer"),
                                        "graph_answer": parsed_answers.get("graph", {}).get("answer"),
                                        "hybrid_answer": parsed_answers.get("hybrid", {}).get("answer"),
                                        "vector_context": parsed_answers.get("vector", {}).get("context", []),
                                        "graph_context": parsed_answers.get("graph", {}).get("context", []),
                                        "hybrid_context": parsed_answers.get("hybrid", {}).get("context", []),
                                        "vector_prompt": parsed_answers.get("vector", {}).get("prompt", ""),
                                        "graph_prompt": parsed_answers.get("graph", {}).get("prompt", ""),
                                        "hybrid_prompt": parsed_answers.get("hybrid", {}).get("prompt", ""),
                                    }
                                else:
                                    payload = { "answer": content }
                            except (json.JSONDecodeError, AttributeError):
                                payload = { "answer": content }
                        elif langgraph_node == "check_hallucination":
                            payload = {}
                            if "hallucination_details" in parsed:
                                payload["hallucination_details"] = parsed["hallucination_details"]
                            if "hallucination_details_by_method" in parsed:
                                payload["hallucination_details_by_method"] = parsed["hallucination_details_by_method"]
                                for method, details in parsed.get("hallucination_details_by_method", {}).items():
                                    if isinstance(details, dict):
                                        payload[f"{method}_hallucination_binary"] = details.get("binary_score")
                                        payload[f"{method}_hallucination_grounded"] = details.get("grounded_statements")
                                        payload[f"{method}_hallucination_total"] = details.get("total_statements")
                            if "ragas_scores" in parsed:
                                payload["ragas_scores"] = parsed["ragas_scores"]
                            if "ragas_scores_by_method" in parsed:
                                payload["ragas_scores_by_method"] = parsed["ragas_scores_by_method"]
                                for method, scores in parsed.get("ragas_scores_by_method", {}).items():
                                    if isinstance(scores, dict):
                                        for metric_name, value in scores.items():
                                            payload[f"{method}_ragas_{metric_name}"] = value
                            if not payload and parsed:
                                payload = parsed
                            if not payload:
                                payload = { "check_hallucination": content }
                        elif langgraph_node == "grade_answer":
                            try:
                                if isinstance(content, str):
                                    parsed = json.loads(content)
                                payload = {
                                    "grade_answer": {
                                        "binary_score": parsed.get("binary_score"),
                                        "missing_aspects": parsed.get("missing_aspects", [])
                                    }
                                }
                                if "grade_by_method" in parsed:
                                    payload["grade_by_method"] = parsed["grade_by_method"]
                                    for method, grade in parsed.get("grade_by_method", {}).items():
                                        if isinstance(grade, dict):
                                            payload[f"{method}_grade_binary"] = grade.get("binary_score")
                                            payload[f"{method}_grade_missing_aspects"] = grade.get("missing_aspects", [])
                            except Exception as e:
                                logger.warning(f"Parsing grade_answer failed: {e}")
                                payload = {"grade_answer": {"binary_score": "error", "missing_aspects": []}}
                        elif langgraph_node == "compute_ragas":
                            payload = {}
                            try:
                                if isinstance(content, str):
                                    parsed = json.loads(content)
                                else:
                                    parsed = content if isinstance(content, dict) else {}
                                
                                if "ragas_scores" in parsed:
                                    payload["ragas_scores"] = parsed["ragas_scores"]
                                
                                if "ragas_scores_by_method" in parsed:
                                    payload["ragas_scores_by_method"] = parsed["ragas_scores_by_method"]
                                    for method, scores in parsed.get("ragas_scores_by_method", {}).items():
                                        if isinstance(scores, dict):
                                            for metric_name, value in scores.items():
                                                payload[f"{method}_ragas_{metric_name}"] = value
                            except Exception as e:
                                logger.warning(f"Parsing compute_ragas failed: {e}")
                                payload = {"ragas_scores": {}, "ragas_scores_by_method": {}}
                        else:
                            payload = { langgraph_node or "unknown": content }

                        yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

                    yield f"data: {json.dumps({'status': 'complete'})}\n\n"
                    logger.info("Streaming completed successfully.")
                except Exception as e:
                    logger.error(f"Streaming error: {str(e)}")
                    yield f"data: {json.dumps({'status': 'error', 'error': str(e)})}\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream")

@router.get("/stream-ingestion")
async def stream_ingestion(request: Request, filename: str):
    """
    Führt die Ingestion eines PDFs in den Vector Store aus und streamt Fortschritts-Updates.

    Args:
        filename: Der Name der zu verarbeitenden PDF-Datei.

    Returns:
        StreamingResponse: SSE-Stream mit Ingestion-Fortschritt (0–100%, Status).
    """

    async def event_stream():
        queue = asyncio.Queue()

        def progress_callback(update):
            asyncio.create_task(queue.put(update))

        async def ingest_and_report():
            try:
                async for update in ingest(filename, progress_callback=progress_callback):
                    await queue.put(update)
                await queue.put({"progress": 100, "status": "complete", "filename": filename})
            except Exception as e:
                await queue.put({"status": "error", "message": str(e)})

        asyncio.create_task(ingest_and_report())

        yield f"data: {json.dumps({'status': 'started', 'filename': filename})}\n\n"

        while True:
            try:
                item = await asyncio.wait_for(queue.get(), timeout=6000)

                yield f"data: {json.dumps(item)}\n\n"

                if isinstance(item, dict) and item.get("status") in {"complete", "error", "timeout"}:
                    break

            except asyncio.TimeoutError:
                yield f"data: {json.dumps({'status': 'timeout'})}\n\n"
                break

    return StreamingResponse(event_stream(), media_type="text/event-stream")

@router.get("/status")
async def get_ingestion_status():
    """
    Ruft den Ingestion-Status für alle PDFs in Neo4j ab.

    Verifiziert, ob die gespeicherte Gesamt-Chunk-Anzahl mit den eingebetteten Chunks übereinstimmt.

    Returns:
        list[dict]: [{"name": <filename>, "embedded": True/False}, ...]
    Raises:
        HTTPException: 500 wenn die Neo4j-Abfrage fehlschlägt.
    """

    graph = get_neo4j_graph()

    cypher = """
    MATCH (d:Document)
    OPTIONAL MATCH (d)-[:HAS_CHUNK]->(c:Chunk)
    WITH d.name AS filename,
         d.total_chunks AS total,
         COUNT(c) AS embedded_chunks
    RETURN filename, total, embedded_chunks
    """

    try:
        results = graph.query(cypher)
        status = []

        for row in results:
            total = row["total"] or 0
            embedded = row["embedded_chunks"] == total and total > 0

            status.append({
                "name": row["filename"],
                "embedded": embedded
            })

        return status
    except Exception as e:
        logger.error(f"Failed to fetch ingestion status: {str(e)}")
        raise HTTPException(status_code=500, detail="Error querying Neo4j")

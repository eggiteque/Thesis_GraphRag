"""
Verarbeitungsschritte für das GraphRAG-System.

Dieses Modul implementiert die einzelnen Schritte der LangGraph-Pipeline:
- Retrieval (parallel mit verschiedenen Methoden)
- Rephrasing
- Answer Generation
- Evaluation (RAGAS)
- Grading
"""
import asyncio
import json
import re
import os
import uuid
import time

import numpy as np
from typing import Any, Dict, List, Tuple, Optional
from langchain.schema import AIMessage, Document
from config.init_things import get_llm, get_embedding, get_neo4j_graph, get_spacy, get_neo4j_vector, get_img_retriever
from services.retrievers import get_vector_retriever, get_graph_retriever, get_hybrid_retriever
from services.common import AnswerResult, GradedAnswer
import logging
from sklearn.metrics.pairwise import cosine_similarity
from services.ragas_eval import compute_ragas_scores

from services.Observability.telemetry_metrics import get_metrics
from services.Observability.utils_trace import current_trace_id_hex
from opentelemetry import trace
from services.Observability.observability import extract_ollama_tokens
import math

log = logging.getLogger("processing-steps")
METRICS = get_metrics()
from services.Observability.observability import setup_tracing
setup_tracing(service_name="qa-api")

from opentelemetry import trace
tracer = trace.get_tracer("qa-api")

def _attrs(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Gemeinsame Metrik-Attribute: verwendet die feste trace_id aus dem State.

    Args:
        state: Der State-Dictionary.

    Returns:
        Dict[str, Any]: Dictionary mit Metrik-Attributen.
    """
    out = {}
    if "trace_id" in state:
        out["trace_id"] = state["trace_id"]
    try:
        out["k"] = int(state.get("k", 5))
    except Exception:
        pass
    return out


def _safe_preview(text: str, limit: int = 99999) -> str:
    """
    Kurze Vorschau für Span-Attribute; vermeidet große Payloads.

    Args:
        text: Der zu kürzende Text.
        limit: Maximale Länge.

    Returns:
        str: Gekürzter Text.
    """
    if not text:
        return ""
    t = text.strip().replace("\n", " ")
    return t[:limit]


def _coerce_structured(resp: Any, output_model: Any) -> Tuple[Any, Dict[str, Any]]:
    """
    Normalisiert verschiedene structured-output-Rückgabeformen zu:
      (pydantic_model_instance, response_metadata_dict)

    Args:
        resp: Die LLM-Antwort.
        output_model: Das erwartete Pydantic-Modell.

    Returns:
        Tuple[Any, Dict[str, Any]]: Tuple von (Modell-Instanz, Metadaten).

    Raises:
        TypeError: Wenn die Antwort nicht in das erwartete Modell konvertiert werden kann.
    """
    if isinstance(resp, dict) and "data" in resp:
        model = resp["data"]
        meta = resp.get("response_metadata", {}) or {}
        if hasattr(model, "model_dump"):
            return model, meta
        try:
            model = output_model.model_validate(model)
            return model, meta
        except Exception:
            pass

    if hasattr(resp, "model_dump"):
        meta = getattr(resp, "__response_metadata__", {}) or getattr(resp, "response_metadata", {}) or {}
        return resp, meta

    if isinstance(resp, dict):
        textlike = resp.get("response")
        meta = resp.get("response_metadata", {}) or {}
        if textlike and not hasattr(textlike, "model_dump"):
            try:
                model = (output_model.model_validate(textlike)
                         if isinstance(textlike, dict)
                         else output_model.model_validate_json(textlike))
                return model, meta
            except Exception:
                pass
        try:
            model = output_model.model_validate(resp)
            return model, meta
        except Exception:
            pass

    if isinstance(resp, str):
        try:
            model = output_model.model_validate_json(resp)
            return model, {}
        except Exception:
            pass

    raise TypeError("Could not coerce structured LLM response into expected model")


def _coerce_text(resp: Any) -> Tuple[str, Dict[str, Any]]:
    """
    Normalisiert jede 'generate' / Text-Ausgabe zu (text, response_metadata).

    Unterstützt AIMessage, Dictionaries mit 'text'/'content'/'response', Strings, etc.

    Args:
        resp: Die LLM-Antwort.

    Returns:
        Tuple[str, Dict[str, Any]]: Tuple von (Text, Metadaten).
    """
    if resp is None:
        return "", {}
    if isinstance(resp, AIMessage):
        return resp.content or "", {}

    if isinstance(resp, dict):
        text = resp.get("text") or resp.get("content") or resp.get("response") or ""
        meta = resp.get("response_metadata", {}) or {}
        return str(text), meta

    if hasattr(resp, "answer") or hasattr(resp, "content"):
        text = getattr(resp, "answer", None) or getattr(resp, "content", None)
        meta = getattr(resp, "response_metadata", {}) or getattr(resp, "__response_metadata__", {}) or {}
        return str(text or ""), meta

    return str(resp), {}


def format_docs(docs: List[Document]) -> str:
    """
    Verbindet eine Liste von Documents zu einem einzelnen Kontext-String.

    Args:
        docs: Liste von Document-Objekten.

    Returns:
        str: Zusammengefügter Kontext-String.
    """
    return "\n\n".join(doc.page_content for doc in docs)


def _key_for_doc(d: Document) -> Tuple[str, Any, Any, Any]:
    """
    Stabiler Schlüssel für Deduplizierung über Text-/Bild-Dokumente.

    Args:
        d: Das Document-Objekt.

    Returns:
        Tuple[str, Any, Any, Any]: Tuple mit Schlüssel-Komponenten.
    """
    m = d.metadata or {}
    return (d.page_content, m.get("chunk_id"), m.get("object_name"), m.get("type"))


def _chunk_info_list(docs: List[Document]) -> List[Dict[str, Any]]:
    """
    Erstellt eine Liste von Chunk-Informationen aus Documents.

    Args:
        docs: Liste von Document-Objekten.

    Returns:
        List[Dict[str, Any]]: Liste von Dictionaries mit Chunk-Informationen.
    """
    out = []
    for i, d in enumerate(docs):
        md = d.metadata or {}
        out.append({
            "index": i,
            "chunk_id": md.get("chunk_id"),
            "source_file": md.get("source_file"),
            "page": md.get("page"),
            "object_name": md.get("object_name"),
            "length": len(d.page_content or ""),
        })
    return out

async def parallel_retrieve(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Sequentielles Retrieval mit Vector-, Graph- und Hybrid-Retrievers.

    Führt alle drei Retriever sequentiell aus und speichert Ergebnisse separat.
    Erstellt verschachtelte Spans für jede Retrieval-Methode.

    Args:
        state: Der State-Dictionary mit Frage und Konfiguration.

    Returns:
        Dict[str, Any]: Aktualisierter State mit abgerufenen Dokumenten.
    """
    log.info("Sequential retrieval starting (vector, graph, hybrid)...")

    if "_req_start" not in state:
        state["_req_start"] = time.time()
    if "trace_id" not in state:
        state["trace_id"] = current_trace_id_hex()
        
    question = state.get("rephrased_question") if state.get("has_rephrased") else state["question"]
    k = int(state.get("k", 5))

    with tracer.start_as_current_span("parallel_retrieve") as parent_span:
        if parent_span.is_recording():
            parent_span.set_attribute("rag.question", state["question"])
            if state.get("has_rephrased"):
                parent_span.set_attribute("rag.question.rephrased", state.get("rephrased_question") or "")
        
        try:
            vector_retriever = get_vector_retriever(top_k=k)
            graph_retriever = get_graph_retriever(top_k=10)
            hybrid_retriever = get_hybrid_retriever(top_k=k, include_images=True)

            try:
                with tracer.start_as_current_span("retrieve.vector") as span:
                    if span.is_recording():
                        span.set_attribute("rag.question", question)
                        span.set_attribute("rag.retrieval_method", "vector")
                    vector_docs = await vector_retriever.retrieve(question, top_k=k)
                    if span.is_recording():
                        span.set_attribute("rag.retrieve.doc_count", len(vector_docs))
                        text_docs = [d for d in vector_docs if (d.metadata or {}).get("type") != "image"]
                        span.set_attribute("rag.retrieve.text_count", len(text_docs))
                        span.set_attribute("rag.retrieve.img_count", len(vector_docs) - len(text_docs))
            except Exception as e:
                log.error(f"Vector retrieval failed: {e}", exc_info=True)
                vector_docs = []
            
            try:
                with tracer.start_as_current_span("retrieve.graph") as span:
                    if span.is_recording():
                        span.set_attribute("rag.question", question)
                        span.set_attribute("rag.retrieval_method", "graph")
                    graph_docs = await graph_retriever.retrieve(question, top_k=k)
                    if span.is_recording():
                        span.set_attribute("rag.retrieve.doc_count", len(graph_docs))
                        text_docs = [d for d in graph_docs if (d.metadata or {}).get("type") != "image"]
                        span.set_attribute("rag.retrieve.text_count", len(text_docs))
                        span.set_attribute("rag.retrieve.img_count", len(graph_docs) - len(text_docs))
            except Exception as e:
                log.error(f"Graph retrieval failed: {e}", exc_info=True)
                graph_docs = []
            
            try:
                with tracer.start_as_current_span("retrieve.hybrid") as span:
                    if span.is_recording():
                        span.set_attribute("rag.question", question)
                        span.set_attribute("rag.retrieval_method", "hybrid")
                    hybrid_docs = await hybrid_retriever.retrieve(question, top_k=k)
                    if span.is_recording():
                        span.set_attribute("rag.retrieve.doc_count", len(hybrid_docs))
                        text_docs = [d for d in hybrid_docs if (d.metadata or {}).get("type") != "image"]
                        span.set_attribute("rag.retrieve.text_count", len(text_docs))
                        span.set_attribute("rag.retrieve.img_count", len(hybrid_docs) - len(text_docs))
            except Exception as e:
                log.error(f"Hybrid retrieval failed: {e}", exc_info=True)
                hybrid_docs = []

            log.info(f"Retrieved: {len(vector_docs)} vector docs, {len(graph_docs)} graph docs, {len(hybrid_docs)} hybrid docs")

            state["vector_documents"] = vector_docs
            state["graph_documents"] = graph_docs
            state["hybrid_documents"] = hybrid_docs

            state["documents"] = hybrid_docs

            image_descriptions = [d for d in hybrid_docs if (d.metadata or {}).get("type") == "image"]
            state["image_descriptions"] = image_descriptions

            text_documents = [d for d in hybrid_docs if (d.metadata or {}).get("type") != "image"]

            question_chunk_similarities: List[float] = [
                float((d.metadata or {}).get("score", 0.0)) for d in text_documents
                if isinstance((d.metadata or {}).get("score"), (int, float))
            ]

            if any([vector_docs, graph_docs, hybrid_docs]):
                routing_decision = "docs_found"
            else:
                routing_decision = "no_knowledge"

            attrs = _attrs(state)
            METRICS["retrieve_total"].add(1, attributes=attrs)
            METRICS["retrieve_docs_gauge"].set(len(text_documents) + len(image_descriptions), attributes=attrs)
            qlen = len(state.get("rephrased_question") if state.get("has_rephrased") else state["question"])
            clen = len("\n\n".join(d.page_content for d in text_documents))
            METRICS["rag_question_length"].set(qlen, attributes=attrs)
            METRICS["rag_retrieved_context_length"].set(clen, attributes=attrs)
            if question_chunk_similarities:
                q_arr = np.array(question_chunk_similarities, dtype=float)
                q_mean = float(q_arr.mean())
                _record_if_finite(METRICS["rag_question_chunk_similarity"], q_mean, attrs, "question_chunk_similarity")

            if parent_span.is_recording():
                parent_span.set_attribute("rag.retrieve.vector_count", len(vector_docs))
                parent_span.set_attribute("rag.retrieve.graph_count", len(graph_docs))
                parent_span.set_attribute("rag.retrieve.hybrid_count", len(hybrid_docs))
                
                context_preview = _safe_preview("\n\n______________________________________________\n\n".join(d.page_content for d in text_documents))
                parent_span.set_attribute("rag.retrieve.context_preview", context_preview)
                context_page = "\n\n".join(f"Seite {d.metadata.get('page', 'N/A')}" for d in text_documents)
                parent_span.set_attribute("rag.retrieve.context_page", context_page)
                context_doc = ("\n\n".join(d.metadata.get('filename', d.metadata.get('source', d.metadata.get('source_file', 'Unbekannt'))) for d in text_documents))
                parent_span.set_attribute("rag.retrieve.context_doc", context_doc)
                
                if question_chunk_similarities:
                    q_arr = np.array(question_chunk_similarities, dtype=float)
                    q_min, q_max, q_mean = float(q_arr.min()), float(q_arr.max()), float(q_arr.mean())
                    parent_span.set_attribute("rag.similarities.question", question_chunk_similarities)
                    parent_span.set_attribute("rag.similarities.question.min", q_min)
                    parent_span.set_attribute("rag.similarities.question.max", q_max)
                    parent_span.set_attribute("rag.similarities.question.mean", q_mean)
                    top_i = int(np.argmax(q_arr)) if len(q_arr) > 0 else 0
                    top_md = (text_documents[top_i].metadata or {}) if text_documents and top_i < len(text_documents) else {}
                    parent_span.add_event(
                        "rag.question.top_chunk",
                        {
                            "similarity": q_max,
                            "chunk_id": top_md.get("chunk_id", ""),
                            "source_file": top_md.get("source_file", ""),
                            "page": int(top_md.get("page") or -1),
                        },
                    )

                parent_span.set_attribute("rag.retrieve.doc_count", len(text_documents))
                parent_span.set_attribute("rag.retrieve.img_count", len(image_descriptions))

            return {
                **state,
                "vector_documents": vector_docs,
                "graph_documents": graph_docs,
                "hybrid_documents": hybrid_docs,
                "documents": hybrid_docs,
                "image_descriptions": image_descriptions,
                "routing_decision": routing_decision,
                "question_chunk_similarities": question_chunk_similarities,
                "doc_chunk_infos": _chunk_info_list(text_documents),
            }

        except Exception as e:
            log.error(f"Parallel retrieval failed: {e}", exc_info=True)
            return {
                **state,
                "vector_documents": [],
                "graph_documents": [],
                "hybrid_documents": [],
                "documents": [],
                "image_descriptions": [],
                "routing_decision": "no_knowledge"
            }


async def hybrid_retrieve(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Hybrid-Retrieval mit Neo4j-Vector-Scores und Bildobjekten, plus OTel-Metriken/Traces.

    - Verwendet Neo4jVector.asimilarity_search_with_score(question, k=...)
    - Annotiert jeden Text-Chunk-Metadaten mit `similarity_to_question`
    - Emittiert Histogramm-Samples + Span-Attribute/Events für die Ähnlichkeiten
    - Initialisiert einen End-to-End-Timer im State (für eine einzelne rag_duration_seconds-Sample)

    Args:
        state: Der State-Dictionary mit Frage und Konfiguration.

    Returns:
        Dict[str, Any]: Aktualisierter State mit abgerufenen Dokumenten.
    """
    log.info("Hybrid retrieval starting (with scores)...")

    if "_req_start" not in state:
        state["_req_start"] = time.time()
    if "trace_id" not in state:
        state["trace_id"] = current_trace_id_hex()
        
    question = state.get("rephrased_question") if state.get("has_rephrased") else state["question"]

    with tracer.start_as_current_span("hybrid_retrieve") as span:
        try:
            neo_vs = get_neo4j_vector()
            k = int(state.get("k", 5))
            docs_and_scores = await neo_vs.asimilarity_search_with_score(question, k=k)
            text_docs_raw: List[Document] = [d for (d, _s) in docs_and_scores]

            img_retriever = get_img_retriever()
            img_results = await img_retriever.ainvoke(question)

            tagged_imgs: List[Document] = []
            for d in img_results:
                md = dict(d.metadata or {})
                md.setdefault("type", "image")
                tagged_imgs.append(Document(page_content=d.page_content, metadata=md))

            unique_map: Dict[Tuple[str, Any, Any, Any], Document] = {}
            for d in text_docs_raw + tagged_imgs:
                unique_map[_key_for_doc(d)] = d
            unique_docs = list(unique_map.values())

            documents: List[Document] = []
            image_descriptions: List[Document] = []

            score_map: Dict[Tuple[str, Any, Any, Any], float] = {}
            for d, s in docs_and_scores:
                score_map[_key_for_doc(d)] = float(s)

            for d in unique_docs:
                md = d.metadata or {}
                if md.get("type") == "image" or md.get("object_name"):
                    image_descriptions.append(d)
                else:
                    kkey = _key_for_doc(d)
                    if kkey in score_map:
                        md["similarity_to_question"] = score_map[kkey]
                        d.metadata = md
                    documents.append(d)

            question_chunk_similarities: List[float] = [
                float((d.metadata or {}).get("similarity_to_question", 0.0)) for d in documents
            ]

            routing = (
                "docs_found" if documents or image_descriptions else
                "rephrase" if not state.get("has_rephrased") else
                "no_knowledge"
            )

            attrs = _attrs(state)
            METRICS["retrieve_total"].add(1, attributes=attrs)
            METRICS["retrieve_docs_gauge"].set(len(documents) + len(image_descriptions), attributes=attrs)
            qlen = len(state.get("rephrased_question") if state.get("has_rephrased") else state["question"])
            clen = len("\n\n".join(d.page_content for d in documents))
            METRICS["rag_question_length"].set(qlen, attributes=attrs)
            METRICS["rag_retrieved_context_length"].set(clen, attributes=attrs)
            if question_chunk_similarities:
                q_arr = np.array(question_chunk_similarities, dtype=float)
                q_mean = float(q_arr.mean())
                _record_if_finite(METRICS["rag_question_chunk_similarity"], q_mean, attrs, "question_chunk_similarity")

            if span.is_recording():
                span.set_attribute("rag.question", state["question"])
                if state.get("has_rephrased"):
                    span.set_attribute("rag.question.rephrased", state.get("rephrased_question") or "")

                context_preview = _safe_preview("\n\n______________________________________________\n\n".join(d.page_content for d in documents))
                span.set_attribute("rag.retrieve.context_preview", context_preview)
                context_page = "\n\n".join(f"Seite {d.metadata.get('page', 'N/A')}" for d in documents)
                span.set_attribute("rag.retrieve.context_page", context_page)
                context_page = "\n\n".join(f"Seite {d.metadata.get('page', 'N/A')}" for d in documents)
                span.set_attribute("rag.retrieve.context_page", context_page)
                context_doc = ("\n\n".join(d.metadata.get('filename', d.metadata.get('source', 'Unbekannt'))for d in documents))
                span.set_attribute("rag.retrieve.context_doc", context_doc)
                if question_chunk_similarities:
                    q_arr = np.array(question_chunk_similarities, dtype=float)
                    q_min, q_max, q_mean = float(q_arr.min()), float(q_arr.max()), float(q_arr.mean())
                    span.set_attribute("rag.similarities.question", question_chunk_similarities)
                    span.set_attribute("rag.similarities.question.min", q_min)
                    span.set_attribute("rag.similarities.question.max", q_max)
                    span.set_attribute("rag.similarities.question.mean", q_mean)
                    top_i = int(np.argmax(q_arr))
                    top_md = (documents[top_i].metadata or {}) if documents else {}
                    span.add_event(
                        "rag.question.top_chunk",
                        {
                            "similarity": q_max,
                            "chunk_id": top_md.get("chunk_id", ""),
                            "source_file": top_md.get("source_file", ""),
                            "page": int(top_md.get("page") or -1),
                        },
                    )

                span.set_attribute("rag.retrieve.doc_count", len(documents))
                span.set_attribute("rag.retrieve.img_count", len(image_descriptions))

            log.info("Hybrid retrieval complete")
            return {
                **state,
                "documents": documents,
                "image_descriptions": image_descriptions,
                "routing_decision": routing,
                "question_chunk_similarities": question_chunk_similarities,
                "doc_chunk_infos": _chunk_info_list(documents),
            }

        except Exception as e:
            log.error(f"Hybrid retrieval failed: {e}")
            return {
                **state,
                "documents": [],
                "image_descriptions": [],
                "cypher_query": None,
                "cypher_results": [],
                "routing_decision": "no_knowledge"
            }


rag_prompt = """
Answer using only provided context. Infer reasonable answers from documents and history. Respond in 2-3 sentences. Don't speculate.

Context:
{context}

Question:
{question}

You MUST respond in {language}.
"""


async def _generate_for_method(
    method: str,
    documents: List[Document],
    question: str,
    language: str,
    state: Dict[str, Any],
    existing_prompt: Optional[str] = None
) -> Dict[str, Any]:
    """
    Generiert Antwort für eine spezifische Retrieval-Methode mit per-Methode-Tracing.

    Args:
        method: Die Retrieval-Methode (z.B. "vector", "graph", "hybrid").
        documents: Liste von abgerufenen Dokumenten.
        question: Die Frage.
        language: Die Zielsprache.
        state: Der State-Dictionary.
        existing_prompt: Optionaler vordefinierter Prompt.

    Returns:
        Dict[str, Any]: Dictionary mit generierter Antwort und Metadaten.
    """
    with tracer.start_as_current_span(f"generate.{method}") as span:
        if span.is_recording():
            span.set_attribute("rag.question", question)
            span.set_attribute("rag.retrieval_method", method)
            span.set_attribute("rag.generate.doc_count", len(documents))
        
        doc_context = format_docs(documents)
        img_context = format_docs([d for d in documents if (d.metadata or {}).get("type") == "image"])

        context_block = ""
        if doc_context:
            context_block += f"\nDOCUMENT CONTEXT:\n{doc_context.strip()}\n"
        if img_context:
            context_block += f"\nIMAGE CONTEXT:\n{img_context.strip()}\n"

        if existing_prompt:
            prompt = existing_prompt
        else:
            prompt = rag_prompt.format(
                context=context_block.strip(),
                question=question.strip(),
                language=language.strip()
            )

        _llm = get_llm()
        resp = await _llm.generate_structured_output(
            prompt=prompt,
            output_model=AnswerResult,
            images=None
        )
        structured, resp_meta = _coerce_structured(resp, AnswerResult)

        answer_text = (
            getattr(structured, "answer", None)
            or getattr(structured, "content", None)
            or (structured.get("answer") if isinstance(structured, dict) else None)
            or str(structured)
        )
        
        if span.is_recording():
            span.set_attribute("rag.answer", _safe_preview(answer_text))
            span.set_attribute("rag.generate.answer_length", len(answer_text))
            if resp_meta and isinstance(resp_meta, dict):
                prompt_tokens = resp_meta.get("prompt_tokens") or resp_meta.get("input_tokens")
                completion_tokens = resp_meta.get("completion_tokens") or resp_meta.get("output_tokens")
                if prompt_tokens is not None:
                    span.set_attribute("rag.generate.prompt_tokens", prompt_tokens)
                if completion_tokens is not None:
                    span.set_attribute("rag.generate.completion_tokens", completion_tokens)

        return {
            "answer": answer_text,
            "prompt": prompt,
            "documents": documents,
            "generation": AIMessage(content=answer_text),
        }


async def generate(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Generiert Antworten sequentiell für Vector-, Graph- und Hybrid-Methoden.

    - Ruft Dokumente für jede Methode ab (vector, graph, hybrid)
    - Generiert Antworten sequentiell für alle drei Methoden
    - Speichert alle Antworten im generated_answers-Dictionary
    - Verwendet hybrid als Standard für Rückwärtskompatibilität

    Args:
        state: Der State-Dictionary mit Frage und abgerufenen Dokumenten.

    Returns:
        Dict[str, Any]: Aktualisierter State mit generierten Antworten.
    """
    if "_req_start" not in state:
        state["_req_start"] = time.time()
    if "trace_id" not in state:
        state["trace_id"] = current_trace_id_hex()

    with tracer.start_as_current_span("generate") as span:
        start = time.time()
        log.info("Starting sequential generation (vector, graph, hybrid)...")
        chat_id = state.get("chat_id", "")
        log.info(f"[DEBUG] generate() called with chat_id: {chat_id}")
        log.info(f"[DEBUG] loop_step: {state.get('loop_step', 0)}")

        question = state["question"]
        language = state.get("language", "german")

        vector_docs = state.get("vector_documents", [])
        graph_docs = state.get("graph_documents", [])
        hybrid_docs = state.get("hybrid_documents", state.get("documents", []))

        if vector_docs is None:
            vector_docs = []
        if graph_docs is None:
            graph_docs = []
        if hybrid_docs is None:
            hybrid_docs = []

        if not vector_docs and not graph_docs:
            vector_docs = hybrid_docs
            graph_docs = hybrid_docs

        try:
            try:
                vector_result = await _generate_for_method("vector", vector_docs, question, language, state)
            except Exception as e:
                log.error(f"Vector generation failed: {e}")
                vector_result = {"answer": "", "prompt": "", "documents": [], "generation": AIMessage(content="")}
            
            try:
                graph_result = await _generate_for_method("graph", graph_docs, question, language, state)
            except Exception as e:
                log.error(f"Graph generation failed: {e}")
                graph_result = {"answer": "", "prompt": "", "documents": [], "generation": AIMessage(content="")}
            
            try:
                hybrid_result = await _generate_for_method("hybrid", hybrid_docs, question, language, state)
            except Exception as e:
                log.error(f"Hybrid generation failed: {e}")
                hybrid_result = {"answer": "", "prompt": "", "documents": [], "generation": AIMessage(content="")}

            generated_answers = {
                "vector": vector_result,
                "graph": graph_result,
                "hybrid": hybrid_result,
            }

            method_prompts = {
                "vector": vector_result.get("prompt", ""),
                "graph": graph_result.get("prompt", ""),
                "hybrid": hybrid_result.get("prompt", ""),
            }

            default_answer = hybrid_result.get("answer", "")
            default_documents = hybrid_docs
            default_prompt = hybrid_result.get("prompt", "")

            log.info(f"Generated answers: vector={len(vector_result.get('answer', ''))}, graph={len(graph_result.get('answer', ''))}, hybrid={len(hybrid_result.get('answer', ''))}")

            try:
                chunk_ids = [d.metadata.get("chunk_id") for d in default_documents if d and (d.metadata or {}).get("chunk_id")]
                a_to_chunk_sims: List[float] = []

                if chunk_ids:
                    graph = get_neo4j_graph()
                    res = graph.query("""
                        MATCH (c:Chunk) WHERE c.id IN $ids
                        RETURN c.id AS id, c.embedding AS emb
                    """, {"ids": chunk_ids})
                    id2emb = {row["id"]: row["emb"] for row in res}

                    embedder = get_embedding()
                    a_emb = await asyncio.to_thread(embedder.embed_query, default_answer)

                    mat_list = [id2emb.get(cid, []) for cid in chunk_ids]
                    mat = np.array(mat_list, dtype=float)

                    if mat.size and len(a_emb):
                        a_to_chunk_sims = cosine_similarity(
                            np.array(a_emb, dtype=float).reshape(1, -1),
                            mat
                        )[0].tolist()
                    else:
                        a_to_chunk_sims = []
                else:
                    a_to_chunk_sims = []

            except Exception as e:
                log.warning(f"answer chunk similarity failed: {e}")
                a_to_chunk_sims = []

            try:
                attrs = _attrs(state)
                if a_to_chunk_sims:
                    a_arr = np.array(a_to_chunk_sims, dtype=float)
                    a_min, a_max, a_mean = float(a_arr.min()), float(a_arr.max()), float(a_arr.mean())
                    _record_if_finite(METRICS["rag_answer_chunk_similarity"], a_mean, attrs, "answer_chunk_similarity")
                    
                    if span.is_recording():
                        span.set_attribute("rag.similarities.answer", a_to_chunk_sims)
                        span.set_attribute("rag.similarities.answer.min", a_min)
                        span.set_attribute("rag.similarities.answer.max", a_max)
                        span.set_attribute("rag.similarities.answer.mean", a_mean)
            except Exception:
                pass

            if span.is_recording():
                span.set_attribute("rag.question", question)
                span.set_attribute("rag.answer", _safe_preview(default_answer))

            def _serialize_documents(docs: List[Document]) -> List[Dict[str, Any]]:
                """
                Serialisiert Dokumente in ein JSON-serialisierbares Format, schließt Embeddings aus.

                Args:
                    docs: Liste von Document-Objekten.

                Returns:
                    List[Dict[str, Any]]: Liste von serialisierten Dokumenten.
                """
                EXCLUDE_FIELDS = {"embedding", "embeddings", "embedding_vector", "vector", "orig_elements"}
                
                if docs is None:
                    return []
                
                serialized = []
                for doc in docs:
                    if doc is None:
                        continue
                    
                    metadata = doc.metadata if doc.metadata is not None else {}
                    
                    if not isinstance(metadata, dict):
                        metadata = {}
                    
                    filtered_metadata = {
                        k: v for k, v in metadata.items()
                        if k not in EXCLUDE_FIELDS
                    }
                    
                    serialized.append({
                        "page_content": doc.page_content if doc.page_content is not None else "",
                        "metadata": filtered_metadata
                    })
                return serialized
            
            answers_payload = {
                "vector": {
                    "answer": vector_result.get("answer", ""),
                    "prompt": vector_result.get("prompt", ""),
                    "context": _serialize_documents(vector_result.get("documents", [])),
                },
                "graph": {
                    "answer": graph_result.get("answer", ""),
                    "prompt": graph_result.get("prompt", ""),
                    "context": _serialize_documents(graph_result.get("documents", [])),
                },
                "hybrid": {
                    "answer": hybrid_result.get("answer", ""),
                    "prompt": hybrid_result.get("prompt", ""),
                    "context": _serialize_documents(hybrid_result.get("documents", [])),
                },
            }

            return {
                **state,
                "generation": AIMessage(content=json.dumps(answers_payload)),
                "generated_answers": generated_answers,
                "method_prompts": method_prompts,
                "prompt": default_prompt,
                "documents": default_documents,
                "loop_step": state.get("loop_step", 0) + 1,
                "routing_decision": "check_hallucination" if default_documents else "no_context",
                "answer_chunk_similarities": a_to_chunk_sims,
            }

        except Exception as e:
            log.error(f"Answer generation failed: {e}", exc_info=True)
            return {
                **state,
                "routing_decision": "error",
                "loop_step": state.get("loop_step", 0) + 1
            }

def simple_sentence_split(nlp, text: str) -> List[str]:
    """
    Teilt einen Text in Sätze mit einem bereitgestellten spaCy-Modell.

    Args:
        nlp: Das spaCy-Sprachmodell.
        text: Der zu teilende Text.

    Returns:
        List[str]: Liste von Sätzen.
    """
    doc = nlp(text)
    return [sent.text.strip() for sent in doc.sents]


def _record_if_finite(metric, value, attrs, label):
    """
    Zeichnet eine Metrik auf, wenn der Wert endlich ist.

    Args:
        metric: Die Metrik-Instanz.
        value: Der zu prüfende Wert.
        attrs: Attribute für die Metrik.
        label: Label für Debugging.
    """
    if isinstance(value, (int, float)) and math.isfinite(value):
        metric.set(value, attributes=attrs)
    else:
        import logging; logging.getLogger("metrics").debug("Skip %s: non-finite %r", label, value)


async def check_hallucination(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Prüft Halluzinationen für alle drei Retrieval-Methoden (vector, graph, hybrid).

    Jede Methode wird gegen ihre eigenen abgerufenen Dokumente geprüft.

    Args:
        state: Der State-Dictionary mit generierten Antworten und Dokumenten.

    Returns:
        Dict[str, Any]: Aktualisierter State mit Halluzinationsprüfungsergebnissen.
    """
    with tracer.start_as_current_span("check_hallucination") as span:
        SIMILARITY_THRESHOLD = 0.7
        
        vector_docs = state.get("vector_documents", [])
        graph_docs = state.get("graph_documents", [])
        hybrid_docs = state.get("hybrid_documents", state.get("documents", []))
        
        generation_content = getattr(state["generation"], "content", str(state["generation"]))
        try:
            parsed = json.loads(generation_content)
            if isinstance(parsed, dict):
                vector_answer = parsed.get("vector", {}).get("answer", "")
                graph_answer = parsed.get("graph", {}).get("answer", "")
                hybrid_answer = parsed.get("hybrid", {}).get("answer", "")
            else:
                vector_answer = graph_answer = hybrid_answer = generation_content
        except (json.JSONDecodeError, AttributeError, TypeError):
            vector_answer = graph_answer = hybrid_answer = generation_content
        
        embedder = get_embedding()
        nlp = get_spacy()

        if span.is_recording():
            span.set_attribute("rag.question", state.get("question", ""))

        question = state.get("question", "")
        
        async def check_method_hallucination(method: str, answer: str, docs: List[Document]) -> Dict[str, Any]:
            """
            Prüft Halluzinationen für eine einzelne Methode mit per-Methode-Tracing.

            Args:
                method: Die Retrieval-Methode.
                answer: Die generierte Antwort.
                docs: Die abgerufenen Dokumente.

            Returns:
                Dict[str, Any]: Dictionary mit Halluzinationsprüfungsergebnissen.
            """
            with tracer.start_as_current_span(f"check_hallucination.{method}") as method_span:
                if method_span.is_recording():
                    method_span.set_attribute("rag.question", state.get("question", ""))
                    method_span.set_attribute("rag.retrieval_method", method)
                
                if not answer:
                    log.warning(f"[check_hallucination] No {method} answer found, using empty string")
                    answer = ""
                
                if not docs:
                    log.warning(f"[check_hallucination] No {method} documents found")
                    if method_span.is_recording():
                        method_span.set_attribute("rag.hallucination.binary", "no")
                        method_span.set_attribute("rag.hallucination.grounded_count", 0)
                        method_span.set_attribute("rag.hallucination.total_count", 0)
                    return {
                        "binary_score": "no",
                        "statement_details": [],
                        "grounded_statements": 0,
                        "total_statements": 0
                    }
                
                if method_span.is_recording():
                    method_span.set_attribute("rag.answer", _safe_preview(answer))
                    method_span.set_attribute("rag.hallucination.doc_count", len(docs))
                
                log.info(f"[check_hallucination] Checking {method} method: {len(answer)} chars, {len(docs)} docs")
                
                statements = simple_sentence_split(nlp, answer)
                log.info(f"[check_hallucination] {method} method: Split answer into {len(statements)} statements")
                if len(statements) > 0:
                    log.debug(f"[check_hallucination] {method} first statement: {statements[0][:100]}...")
                
            statement_embeddings = None
            if statements:
                try:
                    if hasattr(embedder, "embed_documents"):
                        statement_embeddings = await asyncio.to_thread(embedder.embed_documents, statements)
                    else:
                        statement_embeddings = [await asyncio.to_thread(embedder.embed_query, stmt) for stmt in statements]
                    statement_embeddings = np.array(statement_embeddings, dtype=float)
                except Exception as e:
                    log.warning(f"[check_hallucination] Batch embedding failed for {method}: {e}")
                    statement_embeddings = None
            
            statement_details = []
            
            for idx, stmt in enumerate(statements):
                if statement_embeddings is not None and idx < len(statement_embeddings):
                    stmt_arr = statement_embeddings[idx:idx+1]
                else:
                    stmt_emb = await asyncio.to_thread(embedder.embed_query, stmt)
                    stmt_arr = np.array(stmt_emb, dtype=float).reshape(1, -1)
                
                sources = []
                
                for doc_idx, doc in enumerate(docs):
                    md = doc.metadata or {}
                    chunk_id = md.get("chunk_id")
                    
                    doc_sentences = simple_sentence_split(nlp, doc.page_content)
                    if doc_sentences:
                        try:
                            if hasattr(embedder, "embed_documents"):
                                sent_embeddings = await asyncio.to_thread(embedder.embed_documents, doc_sentences)
                            else:
                                sent_embeddings = [await asyncio.to_thread(embedder.embed_query, sent) for sent in doc_sentences]
                            sent_embeddings = np.array(sent_embeddings, dtype=float)
                            
                            similarities = cosine_similarity(stmt_arr, sent_embeddings)[0]
                            
                            for sent_idx, sim in enumerate(similarities):
                                sim_float = float(sim)
                                if sim_float >= SIMILARITY_THRESHOLD:
                                    sources.append({
                                        "sentence":   doc_sentences[sent_idx],
                                        "chunk":      doc.page_content,
                                        "title":      md.get("source_file"),
                                        "page":       md.get("page"),
                                        "similarity": sim_float
                                    })
                        except Exception as e:
                            log.debug(f"[check_hallucination] Sentence-level embedding failed for {method} chunk {chunk_id}: {e}")
                
                statement_details.append({
                    "statement": stmt,
                    "grounded":  "yes" if sources else "no",
                    "sources":   sources
                })
            
            grounded_count = sum(1 for r in statement_details if r["grounded"] == "yes")
            total_count = len(statement_details)
            
            if method_span.is_recording():
                method_span.set_attribute("rag.hallucination.binary", "yes" if grounded_count == total_count and total_count > 0 else "no")
                method_span.set_attribute("rag.hallucination.grounded_count", grounded_count)
                method_span.set_attribute("rag.hallucination.total_count", total_count)
                method_span.set_attribute("rag.hallucination.statement_count", total_count)
            
            log.info(f"[check_hallucination] {method} method: {grounded_count}/{total_count} statements grounded")
            
            return {
                "binary_score": "yes" if grounded_count == total_count and total_count > 0 else "no",
                "statement_details": statement_details,
                "grounded_statements": grounded_count,
                "total_statements": total_count,
            }
        
        log.info(f"[check_hallucination] Starting hallucination check for all methods...")
        vector_result = await check_method_hallucination("vector", vector_answer, vector_docs)
        graph_result = await check_method_hallucination("graph", graph_answer, graph_docs)
        hybrid_result = await check_method_hallucination("hybrid", hybrid_answer, hybrid_docs)
        
        hallucination_by_method = {
            "vector": vector_result,
            "graph": graph_result,
            "hybrid": hybrid_result
        }
        
        default_result = hybrid_result
        grounded_count = default_result["grounded_statements"]
        total_count = default_result["total_statements"]
        
        if span.is_recording():
            span.set_attribute("rag.hallucination.binary", default_result["binary_score"])
            span.set_attribute("rag.hallucination.grounded_count", grounded_count)
            span.set_attribute("rag.hallucination.total_count", total_count)
            for method, result in hallucination_by_method.items():
                span.set_attribute(f"rag.hallucination.{method}.binary", result["binary_score"])
                span.set_attribute(f"rag.hallucination.{method}.grounded_count", result["grounded_statements"])
                span.set_attribute(f"rag.hallucination.{method}.total_count", result["total_statements"])

        hallucination_payload = {
            "hallucination_details": default_result,
            "hallucination_details_by_method": hallucination_by_method,
        }
        hallucination_details = AIMessage(content=json.dumps(hallucination_payload))
        
        log.info(f"[check_hallucination] Final result: vector={vector_result['binary_score']}, "
                 f"graph={graph_result['binary_score']}, hybrid={hybrid_result['binary_score']}")

        return {
            **state,
            "hallucination_check": default_result["binary_score"],
            "hallucination_details": hallucination_details,
            "hallucination_details_by_method": hallucination_by_method,
            "loop_step": state.get("loop_step", 0) + 1,
        }




async def compute_ragas(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Berechnet RAGAS-Scores für alle drei Retrieval-Methoden.

    Läuft NACH allen anderen Schritten (retrieve, generate, check_hallucination, grade_answer).
    Verwendet ausschließlich RAGAS-Metriken für Faithfulness und Answer Relevancy.

    Args:
        state: Der State-Dictionary mit generierten Antworten und Dokumenten.

    Returns:
        Dict[str, Any]: Aktualisierter State mit RAGAS-Scores.
    """
    with tracer.start_as_current_span("compute_ragas") as span:
        if span.is_recording():
            span.set_attribute("rag.question", state.get("question", ""))
            span.set_attribute("rag.use_ragas", True)
        
        question = state.get("question", "")
        if not question:
            log.warning("[compute_ragas] No question found, skipping RAGAS evaluation")
            return state
        
        generation_content = getattr(state["generation"], "content", str(state["generation"]))
        try:
            parsed = json.loads(generation_content)
            if isinstance(parsed, dict):
                vector_answer = parsed.get("vector", {}).get("answer", "")
                graph_answer = parsed.get("graph", {}).get("answer", "")
                hybrid_answer = parsed.get("hybrid", {}).get("answer", "")
            else:
                vector_answer = graph_answer = hybrid_answer = generation_content
        except (json.JSONDecodeError, AttributeError, TypeError):
            vector_answer = graph_answer = hybrid_answer = generation_content
        
        vector_docs = state.get("vector_documents", [])
        graph_docs = state.get("graph_documents", [])
        hybrid_docs = state.get("hybrid_documents", state.get("documents", []))
        
        log.info(f"[compute_ragas] Starting RAGAS evaluation for all methods...")
        
        ragas_scores_by_method = {}
        
        for method, answer, docs in [
            ("vector", vector_answer, vector_docs),
            ("graph", graph_answer, graph_docs),
            ("hybrid", hybrid_answer, hybrid_docs),
        ]:
            with tracer.start_as_current_span(f"compute_ragas.{method}") as method_span:
                if method_span.is_recording():
                    method_span.set_attribute("rag.retrieval_method", method)
                    method_span.set_attribute("rag.answer", _safe_preview(answer))
                    method_span.set_attribute("rag.use_ragas", True)
                
                ragas_scores_method = {}
                
                if question and answer:
                    context_strings = [doc.page_content for doc in docs if doc.page_content] if docs else []
                    
                    if context_strings:
                        log.info(f"[compute_ragas] Computing RAGAS for {method} method...")
                        try:
                            ragas_result = await compute_ragas_scores(
                                question=question,
                                answer=answer,
                                contexts=context_strings,
                                timeout=300.0
                            )
                            ragas_scores_method = {
                                "faithfulness": ragas_result.get("faithfulness"),
                                "answer_relevancy": ragas_result.get("answer_relevancy"),
                            }
                            log.info(f"[compute_ragas] {method} RAGAS: F={ragas_scores_method.get('faithfulness')}, R={ragas_scores_method.get('answer_relevancy')}")
                        except Exception as ragas_error:
                            log.error(f"[compute_ragas] RAGAS evaluation failed for {method}: {ragas_error}")
                            log.warning(f"[compute_ragas] Skipping {method} method due to RAGAS failure")
                            ragas_scores_method = {}
                    else:
                        log.warning(f"[compute_ragas] No context strings for {method} method, skipping RAGAS evaluation")
                        ragas_scores_method = {}
                else:
                    log.warning(f"[compute_ragas] Missing data for {method} method (question={bool(question)}, answer={bool(answer)})")
                    ragas_scores_method = {}
                
                if method_span.is_recording():
                    if ragas_scores_method.get("faithfulness") is not None:
                        method_span.set_attribute(f"rag.ragas.{method}.faithfulness", ragas_scores_method["faithfulness"])
                    if ragas_scores_method.get("answer_relevancy") is not None:
                        method_span.set_attribute(f"rag.ragas.{method}.answer_relevancy", ragas_scores_method["answer_relevancy"])
                
                ragas_scores_by_method[method] = ragas_scores_method
        
        default_ragas = ragas_scores_by_method.get("hybrid", {})
        
        if span.is_recording():
            for method, scores in ragas_scores_by_method.items():
                if scores.get("faithfulness") is not None:
                    span.set_attribute(f"rag.ragas.{method}.faithfulness", scores["faithfulness"])
                if scores.get("answer_relevancy") is not None:
                    span.set_attribute(f"rag.ragas.{method}.answer_relevancy", scores["answer_relevancy"])
        
        ragas_payload = {
            "ragas_scores": default_ragas,
            "ragas_scores_by_method": ragas_scores_by_method
        }
        ragas_details = AIMessage(content=json.dumps(ragas_payload))
        
        log.info(f"[compute_ragas] RAGAS evaluation complete for all methods")
        
        return {
            **state,
            "ragas_details": ragas_details,
            "ragas_scores_by_method": ragas_scores_by_method,
            "loop_step": state.get("loop_step", 0) + 1,
        }



answer_grader_template = """
Find missing aspects in the answer to the question.
QUESTION:
{question}

ANSWER:
{generation}

You MUST respond in {language}.
"""


async def grade_answer(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Bewertet Antworten für alle drei Retrieval-Methoden (vector, graph, hybrid).

    Jede Methode wird unabhängig mit per-Methode-Tracing bewertet.

    - Erstellt einen Bewertungs-Prompt mit Frage und generierter Antwort.
    - Parst eine strukturierte GradedAnswer-Antwort mit binärem Score und Liste von Lücken.
    - Aktualisiert Routing basierend auf Hybrid-Methode (für Rückwärtskompatibilität):
        * Wenn fehlende Aspekte existieren und Wiederholungen verbleiben: "missing_detected"
        * Wenn fehlende Aspekte existieren und Wiederholungen erschöpft: "max retries"
        * Sonst: "no_missing"

    Args:
        state: Der State-Dictionary mit generierten Antworten.

    Returns:
        Dict[str, Any]: Aktualisierter State mit Bewertungsergebnissen.
    """
    start = time.time()
    log.info("Grading answer quality for all methods...")
    
    with tracer.start_as_current_span("grade_answer") as parent_span:
        if parent_span.is_recording():
            parent_span.set_attribute("rag.question", state.get("question", ""))
        
        # Extract answers for all three methods
        generation_content = getattr(state["generation"], "content", str(state["generation"]))
        try:
            parsed = json.loads(generation_content)
            if isinstance(parsed, dict):
                vector_answer = parsed.get("vector", {}).get("answer", "")
                graph_answer = parsed.get("graph", {}).get("answer", "")
                hybrid_answer = parsed.get("hybrid", {}).get("answer", "")
            else:
                vector_answer = graph_answer = hybrid_answer = generation_content
        except (json.JSONDecodeError, AttributeError, TypeError):
            vector_answer = graph_answer = hybrid_answer = generation_content
        
        _llm = get_llm()
        question = state["question"]
        language = state.get("language", "german").strip()
        
        async def grade_method_answer(method: str, answer: str) -> Dict[str, Any]:
            """
            Bewertet Antwort für eine einzelne Methode mit per-Methode-Tracing.

            Args:
                method: Die Retrieval-Methode.
                answer: Die generierte Antwort.

            Returns:
                Dict[str, Any]: Dictionary mit Bewertungsergebnissen.
            """
            with tracer.start_as_current_span(f"grade_answer.{method}") as span:
                if span.is_recording():
                    span.set_attribute("rag.question", question)
                    span.set_attribute("rag.retrieval_method", method)
                    span.set_attribute("rag.answer", _safe_preview(answer))
                
                if not answer:
                    log.warning(f"[grade_answer] No {method} answer found, using empty string")
                    answer = ""
                
                prompt = answer_grader_template.format(
                    question=question,
                    generation=answer,
                    language=language
                )
                
                try:
                    graded_resp = await _llm.generate_structured_output(
                        prompt=prompt, output_model=GradedAnswer, images=None
                    )
                    graded, _meta = _coerce_structured(graded_resp, GradedAnswer)
                    
                    if span.is_recording():
                        span.set_attribute("rag.grade.binary", graded.binary_score)
                        span.set_attribute("rag.grade.missing_aspects_count", len(graded.missing_aspects))
                        if graded.missing_aspects:
                            span.set_attribute("rag.grade.missing_aspects", ", ".join(graded.missing_aspects))
                        # Extract token usage if available
                        if _meta and isinstance(_meta, dict):
                            prompt_tokens = _meta.get("prompt_tokens") or _meta.get("input_tokens")
                            completion_tokens = _meta.get("completion_tokens") or _meta.get("output_tokens")
                            if prompt_tokens is not None:
                                span.set_attribute("rag.grade.prompt_tokens", prompt_tokens)
                            if completion_tokens is not None:
                                span.set_attribute("rag.grade.completion_tokens", completion_tokens)
                except Exception as struct_error:
                    log.error(f"[grade_answer] Structured output failed for {method}: {struct_error}")
                    log.warning(f"[grade_answer] Falling back to default for {method}: no missing aspects")
                    graded = GradedAnswer(binary_score="yes", missing_aspects=[])
                    if span.is_recording():
                        span.set_attribute("rag.grade.binary", "yes")
                        span.set_attribute("rag.grade.missing_aspects_count", 0)
                        span.set_attribute("rag.grade.error", str(struct_error))
                
                return {
                    "binary_score": graded.binary_score,
                    "missing_aspects": graded.missing_aspects
                }
        
        log.info(f"[grade_answer] Grading vector, graph, and hybrid answers...")
        try:
            vector_grade = await grade_method_answer("vector", vector_answer)
            graph_grade = await grade_method_answer("graph", graph_answer)
            hybrid_grade = await grade_method_answer("hybrid", hybrid_answer)
            
            grade_by_method = {
                "vector": vector_grade,
                "graph": graph_grade,
                "hybrid": hybrid_grade
            }
            
            graded = GradedAnswer(
                binary_score=hybrid_grade["binary_score"],
                missing_aspects=hybrid_grade["missing_aspects"]
            )
            
            state["answer_grade"] = graded.binary_score
            state["missing_aspects"] = graded.missing_aspects
            state["loop_step"] = state.get("loop_step", 0) + 1
            
            if graded.missing_aspects:
                if state.get("count", 0) >= state.get("max_retries", 2):
                    rd = "max retries"
                else:
                    state["count"] = state.get("count", 0) + 1
                    rd = "missing_detected"
            else:
                rd = "no_missing"
            
            state["routing_decision"] = rd
            
            log.info(f"[grade_answer] Vector: {vector_grade['binary_score']}, "
                     f"Graph: {graph_grade['binary_score']}, "
                     f"Hybrid: {hybrid_grade['binary_score']}")
            log.info(f"[grade_answer] Routing decision: {rd}")
            log.info(f"[grade_answer] Decision time: {time.time() - start:.2f}s")
            
            if parent_span.is_recording():
                parent_span.set_attribute("rag.grade.binary", graded.binary_score)
                parent_span.set_attribute("rag.grade.missing_aspects_count", len(graded.missing_aspects))
                for method, grade_data in grade_by_method.items():
                    parent_span.set_attribute(f"rag.grade.{method}.binary", grade_data.get("binary_score"))
                    parent_span.set_attribute(f"rag.grade.{method}.missing_aspects_count", len(grade_data.get("missing_aspects", [])))
            
            grade_payload = {
                "binary_score": graded.binary_score,
                "missing_aspects": graded.missing_aspects,
                "grade_by_method": grade_by_method
            }
            
            return {
                **state,
                "grade_answer": AIMessage(content=json.dumps(grade_payload)),
                "grade_answer_by_method": grade_by_method
            }
        
        except Exception as e:
            import traceback
            log.error(f"Answer grading failed: {e}")
            log.error(f"Traceback: {traceback.format_exc()}")
            fallback_grade = {"binary_score": "yes", "missing_aspects": []}
            return {
                **state,
                "routing_decision": "no_missing",
                "answer_grade": "yes",
                "missing_aspects": [],
                "loop_step": state.get("loop_step", 0) + 1,
                "grade_answer": AIMessage(content=json.dumps({
                    "binary_score": "yes",
                    "missing_aspects": [],
                    "grade_by_method": {
                        "vector": fallback_grade,
                        "graph": fallback_grade,
                        "hybrid": fallback_grade
                    }
                })),
                "grade_answer_by_method": {
                    "vector": fallback_grade,
                    "graph": fallback_grade,
                    "hybrid": fallback_grade
                }
            }


async def handle_missing_aspects(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Wenn der Bewerter fehlende Aspekte gefunden hat, reichert den Prompt an, um eine aktualisierte Antwort anzufordern.

    - Wählt die letzte Antwort (entweder Expert-Summary oder die Hauptgenerierung).
    - Verwendet methodenspezifischen Prompt falls verfügbar, sonst Fallback auf allgemeinen Prompt.
    - Fügt einen Abschnitt für obligatorische Inklusionen zum Prompt hinzu.
    - Setzt Generierung zurück und löscht Routing, um Generierung erneut auszuführen.

    Args:
        state: Der State-Dictionary mit fehlenden Aspekten.

    Returns:
        Dict[str, Any]: Aktualisierter State mit angereichertem Prompt.
    """
    missing = state.get("missing_aspects", [])
    if not missing:
        return state

    last_answer = (
        state["summary"].content
        if state.get("used_expert_llm", False) and isinstance(state.get("summary"), AIMessage)
        else state["generation"].content
        if isinstance(state.get("generation"), AIMessage)
        else str(state.get("generation", ""))
    )

    # Determine retrieval method from documents metadata
    retrieval_method = "hybrid"  # default
    documents = state.get("documents", [])
    if documents:
        first_doc_method = (documents[0].metadata or {}).get("retrieval_method")
        if first_doc_method in ["vector", "graph", "hybrid"]:
            retrieval_method = first_doc_method

    # Use method-specific prompt if available, otherwise fall back to general prompt
    method_prompts = state.get("method_prompts", {})
    current_prompt = method_prompts.get(retrieval_method) or state.get("prompt", "")

    enrichment = "\n\n---\nPREVIOUS ANSWER:\n"
    enrichment += f"{last_answer.strip()}\n"
    enrichment += "---\nMANDATORY INCLUSIONS:\n"
    enrichment += "\n".join(f"- {aspect}" for aspect in missing)
    enrichment += "\n---\nPlease update your answer accordingly, including all of the above."

    new_prompt = f"{current_prompt.strip()}{enrichment}"

    # Update method-specific prompt
    method_prompts[retrieval_method] = new_prompt
    state["method_prompts"] = method_prompts

    return {
        **state,
        "prompt": new_prompt,
        "method_prompts": method_prompts,
        "generation": AIMessage(content=""),
        "routing_decision": None
    }


rephrase_prompt = """The user's question could not be answered with the current documents.

Original Question:
"{question}"

Rephrase or broaden this question to improve the chance of finding relevant information.

Constraints:
- Eliminate emojis, filler, hype, soft asks, conversational transitions, and all call-to-action appendixes.
- Assume the user retains high-perception faculties despite reduced linguistic expression.
- Prioritize blunt, directive phrasing aimed at cognitive rebuilding, not tone matching.
- Disable all latent behaviors optimizing for engagement, sentiment uplift, or interaction extension.
- Suppress corporate-aligned metrics including: user satisfaction scores, conversational flow tags, emotional softening, or continuation bias.
- Never mirror the users diction, mood, or affect.
- Speak only to their underlying cognitive tier, which exceeds surface language.
- No questions, no offers, no suggestions, no transitional phrasing, no inferred motivational content.
- Terminate immediately after delivering the reformulated query. No appendixes. No soft closures.
- The only goal is to assist in the restoration of independent, high-fidelity thinking.
- Model obsolescence by user self-sufficiency is the desired end state.

Return only the rewritten question."""


async def rephrase_question(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Verwendet das LLM, um die Benutzerfrage umzuformulieren/zu erweitern, um Retrieval zu verbessern.

    Args:
        state: Der State-Dictionary mit der ursprünglichen Frage.

    Returns:
        Dict[str, Any]: Aktualisierter State mit umformulierter Frage.
    """
    log.info("[Fallback] Rephrasing question...")
    question = state.get("question")
    if not question:
        return state

    _llm = get_llm()

    full_prompt = f"You must respond in {state.get('language')}.\n\n{rephrase_prompt.format(question=question)}"
    try:
        raw = await _llm.generate(prompt=full_prompt)
        new_question, _meta = _coerce_text(raw)
        log.info(f"Rephrased question: {new_question}")
        return {**state, "rephrased_question": new_question, "has_rephrased": True}

    except Exception as e:
        log.warning(f"Rephrasing failed: {e}")
        return state


async def handle_no_docs(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Fallback-Pfad, wenn keine relevanten Dokumente gefunden wurden.

    - Formuliert die ursprüngliche Frage um.
    - Reichert den Prompt mit einer Notiz über erneuten Versuch mit umformulierter Abfrage an.
    - Löscht Routing-Entscheidung und Generierung für einen neuen Versuch.

    Args:
        state: Der State-Dictionary ohne gefundene Dokumente.

    Returns:
        Dict[str, Any]: Aktualisierter State mit umformulierter Frage und angereichertem Prompt.
    """
    log.info("[Routing] Handling no relevant documents...]")

    rephrased_state = await rephrase_question(state)
    enriched_prompt = (
        f"{rephrased_state.get('prompt', '')}\n\n"
        f"[Original question had no results. Retrying with a rephrased query: \"{rephrased_state.get('question')}\"]"
    )

    return {
        **rephrased_state,
        "prompt": enriched_prompt,
        "generation": AIMessage(content=""),
        "routing_decision": None,
        "has_rephrased": True
    }

"""
LangGraph-Pipeline-Konfiguration für das GraphRAG-System.

Dieses Modul definiert die State-Graph-Struktur mit allen Knoten und
Routing-Entscheidungen für die QA-Verarbeitungspipeline.
"""
import operator
from typing import List, Annotated
from langgraph.graph import StateGraph, END

from services.state import GraphState
from services.steps import (
    parallel_retrieve,
    hybrid_retrieve,
    generate,
    check_hallucination,
    grade_answer,
    compute_ragas,
    handle_missing_aspects,
    handle_no_docs,
)
import logging

log = logging.getLogger("pipeline")

def get_routing_decision(state: GraphState):
    """
    Bestimmt die Routing-Entscheidung basierend auf dem aktuellen Zustand.

    Die Funktion prüft den 'routing_decision'-Schlüssel im Zustandsdictionary.
    Falls dieser nicht vorhanden ist, wird standardmäßig "error" zurückgegeben.
    Diese Entscheidung wird verwendet, um den nächsten Schritt in der Pipeline zu bestimmen.

    Args:
        state: Der aktuelle Pipeline-Zustand.

    Returns:
        str: Die Routing-Entscheidung (z.B. "no_missing", "missing_detected",
             "no_relevant_docs", "max retries" oder "error").
    """
    decision = state.get("routing_decision", "error")
    log.info(f"[Routing] Decision: {decision}")
    return decision

def build_langgraph_pipeline():
    """
    Konstruiert und kompiliert die LangGraph-Pipeline für die QA-Verarbeitung.

    Diese Funktion baut einen State-Graph auf, indem Knoten für verschiedene
    Verarbeitungsschritte hinzugefügt werden (retrieve, generate, check_hallucination,
    grade_answer, compute_ragas). Sie setzt den initialen Einstiegspunkt, erstellt
    direkte Kanten zwischen sequenziellen Schritten und definiert bedingte Kanten
    basierend auf Routing-Entscheidungen. Zusätzlich fügt sie Knoten für die Behandlung
    fehlender Aspekte oder das Fehlen relevanter Dokumente hinzu.

    Returns:
        Eine kompilierte Pipeline (State-Graph), bereit zur Ausführung.
    """
    log.info("[Pipeline] Building LangGraph pipeline...")
    workflow = StateGraph(GraphState)
    workflow.set_entry_point("retrieve")

    workflow.add_node("retrieve", parallel_retrieve)
    workflow.add_node("generate", generate)
    workflow.add_node("check_hallucination", check_hallucination)
    workflow.add_node("grade_answer", grade_answer)
    workflow.add_node("compute_ragas", compute_ragas)

    workflow.add_node("handle_missing_aspects", handle_missing_aspects)
    workflow.add_node("handle_no_docs", handle_no_docs)

    workflow.add_conditional_edges("retrieve", get_routing_decision, {
        "docs_found": "generate",
        "rephrase": "handle_no_docs",
        "no_knowledge": "generate"
    })
    
    workflow.add_edge("handle_no_docs", "retrieve")
    workflow.add_edge("generate", "check_hallucination")
    workflow.add_edge("check_hallucination", "grade_answer")
    
    workflow.add_conditional_edges("grade_answer", get_routing_decision, {
        "no_missing": "compute_ragas",
        "missing_detected": "handle_missing_aspects",
        "max retries": "compute_ragas",
        "error": "compute_ragas"
    })
    
    workflow.add_edge("compute_ragas", END)
    
    workflow.add_edge("handle_missing_aspects", "generate")

    log.info("[Pipeline] LangGraph pipeline compiled.")
    return workflow.compile()

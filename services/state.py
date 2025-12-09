"""
Zustandsdefinition für das LangGraph-Pipeline.

Dieses Modul definiert die GraphState-TypedDict-Klasse, die den
globalen veränderlichen Zustand durch die LangGraph-Pipeline trägt.
"""
from typing import List, Dict, Any, Optional
from typing_extensions import TypedDict, NotRequired, Literal
from langchain.schema import AIMessage, Document

class GraphState(TypedDict, total=False):
    """
    Globaler veränderlicher Zustand, der durch die LangGraph-Pipeline getragen wird.
    
    Alle Schlüssel sind optional (total=False) und werden von verschiedenen
    Schritten nach Bedarf gesetzt.
    """
    # Input/Question fields
    question: str
    rephrased_question: str
    has_rephrased: bool
    language: str
    chat_id: str
    k: int  # top_k parameter for retrieval
    
    # Generation fields
    generation: AIMessage
    generated_answers: Dict[str, Any]  # Stores answers for vector, graph, hybrid methods
    method_prompts: Dict[str, str]  # Stores prompts per method (vector, graph, hybrid)
    prompt: str  # Default prompt (usually hybrid)
    
    # Document/Retrieval fields
    documents: List[Document]  # Default documents (usually hybrid)
    vector_documents: List[Document]  # Documents from vector retrieval
    graph_documents: List[Document]  # Documents from graph traversal retrieval
    hybrid_documents: List[Document]  # Documents from hybrid retrieval
    image_descriptions: List[Document]  # Image descriptions from retrieval
    doc_chunk_infos: List[Any]  # Chunk metadata information
    
    # Similarity fields
    question_chunk_similarities: List[float]  # Similarities between question and chunks
    answer_chunk_similarities: List[float]  # Similarities between answer and chunks
    
    # Hallucination check fields
    hallucination_check: str  # Binary result (yes/no)
    hallucination_details: AIMessage  # Detailed hallucination results (backward compatibility - hybrid)
    hallucination_details_by_method: Dict[str, Any]  # Per-method hallucination results
    
    # Answer grading fields
    answer_grade: str  # Binary grade (yes/no) - backward compatibility (hybrid)
    grade_answer: AIMessage  # Detailed grading results (backward compatibility - hybrid)
    grade_answer_by_method: Dict[str, Any]  # Per-method grading results
    missing_aspects: List[str]  # Missing aspects list (backward compatibility - hybrid)
    
    # Routing and control flow
    routing_decision: str  # Current routing decision
    loop_step: int  # Current iteration/loop step
    count: int  # Retry counter
    max_retries: int  # Maximum number of retries
    answers: int  # Answer counter
    
    # Expert LLM fields (if used)
    summary: AIMessage  # Expert LLM summary
    used_expert_llm: bool  # Whether expert LLM was used
    
    # Cypher/Graph query fields
    cypher_query: Any  # Cypher query string
    cypher_results: Any  # Results from Cypher query
    
    # Observability fields
    trace_id: str  # OpenTelemetry trace ID
    _req_start: float  # Request start timestamp
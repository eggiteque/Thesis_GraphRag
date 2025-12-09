"""
Initialisierung von LLM-Komponenten, Embeddings und Neo4j-Verbindungen.

Dieses Modul stellt Singleton-Instanzen für LLM-Clients, Embeddings,
Neo4j-Graph-Treiber und Vector-Stores bereit. Es verwaltet die
Lazy-Initialisierung und stellt sicher, dass erforderliche Modelle verfügbar sind.
"""
import os
import spacy
from langchain_ollama import OllamaEmbeddings
from langchain_neo4j import Neo4jVector, Neo4jGraph
from services.llm_api import OllamaClient
from config.logger import get_logger
import requests
import time

log = get_logger("init_things")

_llm = None
_judge_llm = None
_embedding = None
_embedding_model = None
_neo4j_graph = None
_neo4j_vector = None
_chat_vectorstore = None
_chat_retriever = None
_doc_retriever = None
_image_descriptions = None
_image_retriever = None
_entity_vector = None
NEO4J_URL = os.getenv("NEO4J_URI", "bolt://neo4j:7687")
NEO4J_USER = os.getenv("NEO4J_USERNAME", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://ollama:11434")
try:
    _nlp = spacy.load("de_core_news_sm")
except Exception:
    log.warning("Failed to load spacy model, downloading it now.")
    spacy.cli.download("de_core_news_sm")
    _nlp = spacy.load("de_core_news_sm")


REQUIRED_MODELS = ["bge-m3:latest", "gemma3:4b", "gemma3:12b"]

def check_ollama_health(max_retries=30, delay=2):
    """
    Prüft, ob der Ollama-Server gesund ist und antwortet.

    Args:
        max_retries: Maximale Anzahl von Versuchen.
        delay: Wartezeit zwischen Versuchen in Sekunden.

    Returns:
        bool: True wenn der Server gesund ist, sonst False.
    """
    for attempt in range(max_retries):
        try:
            response = requests.get(f"{OLLAMA_BASE_URL}/api/version", timeout=5)
            if response.status_code == 200:
                log.info("Ollama server is healthy")
                return True
        except requests.exceptions.RequestException:
            if attempt < max_retries - 1:
                log.info(f"Waiting for Ollama server... attempt {attempt + 1}/{max_retries}")
                time.sleep(delay)
            else:
                log.error("Ollama server failed to become healthy")
                return False
    return False

def get_available_models():
    """
    Ruft die Liste der in Ollama verfügbaren Modelle ab.

    Returns:
        list[str]: Liste der verfügbaren Modellnamen.
    """
    try:
        response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=10)
        if response.status_code == 200:
            models_data = response.json()
            return [model['name'] for model in models_data.get('models', [])]
        return []
    except requests.exceptions.RequestException as e:
        log.error(f"Failed to get available models: {e}")
        return []

def pull_model(model_name):
    """
    Lädt ein Modell über die Ollama-API herunter.

    Args:
        model_name: Der Name des zu pullenden Modells.

    Returns:
        bool: True wenn erfolgreich, sonst False.
    """
    log.info(f"Pulling model: {model_name}")
    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/pull",
            json={"name": model_name},
            stream=True,
            timeout=6000
        )
        
        if response.status_code == 200:
            for line in response.iter_lines():
                if line:
                    import json
                    try:
                        data = json.loads(line)
                        if 'status' in data:
                            log.info(f"Model {model_name}: {data['status']}")
                        if data.get('status') == 'success':
                            log.info(f"Successfully pulled model: {model_name}")
                            return True
                    except json.JSONDecodeError:
                        continue
        else:
            log.error(f"Failed to pull model {model_name}: {response.status_code}")
            return False
    except requests.exceptions.RequestException as e:
        log.error(f"Error pulling model {model_name}: {e}")
        return False
    return False

def ensure_models_available():
    """
    Stellt sicher, dass alle erforderlichen Modelle verfügbar sind, lädt sie bei Bedarf herunter.

    Raises:
        RuntimeError: Wenn der Ollama-Server nicht erreichbar ist oder ein Modell nicht heruntergeladen werden kann.
    """
    if not check_ollama_health():
        raise RuntimeError("Ollama server is not accessible")
    
    available_models = get_available_models()
    log.info(f"Available models: {available_models}")
    
    missing_models = []
    for model in REQUIRED_MODELS:
        if model not in available_models:
            missing_models.append(model)
    
    if missing_models:
        log.info(f"Missing models: {missing_models}")
        for model in missing_models:
            if not pull_model(model):
                raise RuntimeError(f"Failed to pull required model: {model}")
    else:
        log.info("All required models are available")

def _initialize_llm_components():
    """
    Initialisiert das Embedding-Modell und die Ollama-LLM-Clients.

    Stellt sicher, dass erforderliche Modelle verfügbar sind, bevor sie initialisiert werden.
    """
    global _embedding_model, _embedding, _llm, _judge_llm

    ensure_models_available()

    _embedding_model = "bge-m3:latest"
    _embedding = OllamaEmbeddings(
        model=_embedding_model,
        base_url=OLLAMA_BASE_URL,
        keep_alive=-1
    )

    _llm = OllamaClient(
            model="gemma3:4b",
            base_url=OLLAMA_BASE_URL,
            timeout=60000
        )
    
    _judge_llm = OllamaClient(
            model="gemma3:12b",
            base_url=OLLAMA_BASE_URL,
            timeout=600000
        )


def get_llm():
    """
    Ruft einen prozessweiten Singleton-LLM-Client für Antwortgenerierung ab.

    Verwendet gemma3:4b für schnellere Antwortzeiten.

    Returns:
        OllamaClient: Die lazy-initialisierte Ollama-Client-Instanz (gemma3:4b).
    """
    if _llm is None:
        _initialize_llm_components()
    return _llm


def get_judge_llm():
    """
    Ruft einen prozessweiten Singleton-Judge-LLM-Client für Evaluation und Bewertung ab.

    Verwendet gemma3:12b für Bewertungen.

    Returns:
        OllamaClient: Die lazy-initialisierte Judge-Ollama-Client-Instanz (gemma3:12b).
    """
    if _judge_llm is None:
        _initialize_llm_components()
    return _judge_llm


def get_embedding():
    """
    Ruft einen prozessweiten Singleton-Embedding-Client ab.

    Returns:
        OllamaEmbeddings: Die lazy-initialisierte Embedding-Instanz.
    """
    if _embedding is None:
        _initialize_llm_components()
    return _embedding


def _initialize_neo4j_components():
    """
    Initialisiert Neo4j-Treiber, Vector-Stores und Retriever.

    Setzt (globals):
        _neo4j_graph: Neo4jGraph-Treiber für allgemeine Cypher-Abfragen.
        _neo4j_vector: Vector-Store über `Chunk`-Knoten (Text-Chunks).
        _chat_vectorstore: Vector-Store über `Message`-Knoten (Chat-Speicher).
        _image_descriptions: Vector-Store über `ImageObject`-Knoten (Bildbeschreibungen).
        _image_retriever: Retriever, der `_image_descriptions` umschließt.
        _chat_retriever: Retriever, der `_chat_vectorstore` umschließt.
        _doc_retriever: Retriever, der `_neo4j_vector` umschließt.
    """
    global _neo4j_graph, _neo4j_vector, _chat_vectorstore, _chat_retriever, _doc_retriever, _image_descriptions, _image_retriever, _entity_vector
    
    if os.getenv("SKIP_NEO4J") == "1":
        log.info("Skipping Neo4j initialization (SKIP_NEO4J=1)")
        return

    _neo4j_graph = Neo4jGraph(
        url=NEO4J_URL,
        username=NEO4J_USER,
        password=NEO4J_PASSWORD,
        refresh_schema=True
    )

    _neo4j_vector = Neo4jVector.from_existing_graph(
        url=NEO4J_URL,
        username=NEO4J_USER,
        password=NEO4J_PASSWORD,
        embedding=get_embedding(),
        index_name="retrieval",
        node_label="Chunk",
        text_node_properties=["text"],
        embedding_node_property="embedding"
    )

    _chat_vectorstore = Neo4jVector.from_existing_graph(
        embedding=get_embedding(),
        url=NEO4J_URL,
        username=NEO4J_USER,
        password=NEO4J_PASSWORD,
        index_name="chat_memory",
        node_label="Message",
        text_node_properties=["page_content"],
        embedding_node_property="embedding"
    )

    _image_descriptions = Neo4jVector.from_existing_graph(
        embedding=get_embedding(),
        url=NEO4J_URL,
        username=NEO4J_USER,
        password=NEO4J_PASSWORD,
        index_name="io_desc_idx",
        node_label="ImageObject",
        text_node_properties=["description"],
        embedding_node_property="embedding"
    )
    
    try:
        _entity_vector = Neo4jVector.from_existing_graph(
            embedding=get_embedding(),
            url=NEO4J_URL,
            username=NEO4J_USER,
            password=NEO4J_PASSWORD,
            index_name="entity_retrieval",
            node_label="Entity",
            text_node_properties=["description", "entity_name"],
            embedding_node_property="embedding"
        )
    except Exception as e:
        log.warning(f"Entity vector store not available: {e}. Entity retrieval will be disabled.")
        _entity_vector = None
    
    _image_retriever = _image_descriptions.as_retriever()
    _chat_retriever = _chat_vectorstore.as_retriever()

    search_type = "similarity"
    max_k = 3
    fetch_k = 50
    lambda_mult = 0.25

    search_kwargs = {"k": max_k} if search_type == "similarity" else {
        "k": max_k,
        "fetch_k": fetch_k,
        "lambda_mult": lambda_mult
    }

    _doc_retriever = _neo4j_vector.as_retriever(
        search_type=search_type,
        search_kwargs=search_kwargs
    )


_initialize_llm_components()

def get_neo4j_graph():
    """
    Ruft den Neo4j-Graph-Treiber ab.

    Returns:
        Neo4jGraph: Treiber-Instanz für Cypher-Abfragen.
    """
    if _neo4j_graph is None:
        _initialize_neo4j_components()
    return _neo4j_graph


def get_neo4j_vector():
    """
    Ruft den primären Dokument-Vector-Store (`Chunk`-Knoten) ab.

    Returns:
        Neo4jVector: Vector-Store gebunden an Index 'retrieval'.
    """
    if _neo4j_vector is None:
        _initialize_neo4j_components()
    return _neo4j_vector


def get_chat_vectorstore():
    """
    Ruft den Chat-Speicher-Vector-Store (`Message`-Knoten) ab.

    Returns:
        Neo4jVector: Vector-Store gebunden an Index 'chat_memory'.
    """
    if _chat_vectorstore is None:
        _initialize_neo4j_components()
    return _chat_vectorstore

def get_img_vectorstore():
    """
    Ruft den Bildbeschreibungs-Vector-Store (`ImageObject`-Knoten) ab.

    Returns:
        Neo4jVector: Vector-Store gebunden an Index 'io_desc_idx'.
    """
    if _image_descriptions is None:
        _initialize_neo4j_components()
    return _image_descriptions

def get_chat_retriever():
    """
    Ruft einen Retriever für Chat-Speicher ab.

    Returns:
        BaseRetriever: Retriever für semantische Suche über Chat-Nachrichten.
    """
    if _chat_retriever is None:
        _initialize_neo4j_components()
    return _chat_retriever


def get_doc_retriever():
    """
    Ruft einen Retriever für Dokument-Chunks ab.

    Returns:
        BaseRetriever: Retriever für semantische Suche über Dokument-Chunks.
    """
    if _doc_retriever is None:
        _initialize_neo4j_components()
    return _doc_retriever

def get_img_retriever():
    """
    Ruft einen Retriever für Bildbeschreibungen ab.

    Returns:
        BaseRetriever: Retriever für semantische Suche über Bildbeschriftungen/-beschreibungen.
    """

    if _image_retriever is None:
        _initialize_neo4j_components()
    return _image_retriever

def get_entity_vector():
    """
    Ruft den Entity-Vector-Store (`Entity`-Knoten) ab.

    Returns:
        Neo4jVector: Vector-Store gebunden an Index 'entity_retrieval', oder None wenn nicht verfügbar.
    """
    if _entity_vector is None:
        _initialize_neo4j_components()
    return _entity_vector

def get_spacy():
    """
    Ruft die geladene spaCy-NLP-Pipeline ("de_core_news_sm") ab.

    Returns:
        spacy.language.Language: Fertig verwendbares deutsches spaCy-Modell.
    """
    return _nlp
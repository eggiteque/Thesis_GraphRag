# GraphRAG-System für Frage-Antwort-Anwendungen

Ein umfassendes Retrieval-Augmented Generation (RAG) System, entwickelt für Masterarbeit-Forschung, mit mehreren Retrieval-Methoden (Vector, Graph, Hybrid), Antwortgenerierung, Halluzinationserkennung und umfassender Evaluation mit RAGAS-Metriken.

## Inhaltsverzeichnis

- [Übersicht](#übersicht)
- [Schnellstart](#schnellstart)
- [Architektur](#architektur)
- [Installation & Setup](#installation--setup)
- [API-Dokumentation](#api-dokumentation)
- [Retrieval-Methoden](#retrieval-methoden)
- [Evaluations-Framework](#evaluations-framework)
- [Konfiguration](#konfiguration)
- [Datenfluss & Zustandsverwaltung](#datenfluss--zustandsverwaltung)
- [Einschränkungen](#einschränkungen)
- [Fehlerbehebung](#fehlerbehebung)

---

## Übersicht

Dieses RAG-System implementiert einen Multi-Method-Retrieval-Ansatz kombiniert mit LLM-basierter Antwortgenerierung, Qualitätsbewertung und umfassender Evaluation. Das System ist darauf ausgelegt:

- **Relevanten Kontext abzurufen** mit drei verschiedenen Methoden: Vector-Ähnlichkeit, Graph-Traversierung und Hybrid-Ansätze
- **Antworten zu generieren** mit LLM-Modellen (Ollama) mit methodenspezifischen Prompts
- **Antwortqualität zu evaluieren** durch Halluzinationserkennung und ausschließlich RAGAS-Metriken (Faithfulness, Answer Relevancy)
- **Alle Interaktionen zu verfolgen** mit OpenTelemetry für Observability

### Hauptfunktionen

- **Multi-Method-Retrieval**: Vector-, Graph-Traversierungs- und Hybrid-Retrieval-Strategien
- **Sequenzielle Verarbeitung**: 
  - API verwendet `asyncio.Semaphore(1)` um eine Anfrage zur Zeit zu erzwingen
  - Alle Retrieval- und Generierungsmethoden laufen sequenziell innerhalb jeder Anfrage
  - Gewährleistet deterministische Evaluation und vollständige Datensammlung
- **Pro-Method-Evaluation**: Halluzinationsprüfung, Antwortbewertung und RAGAS-Metriken werden unabhängig für Vector-, Graph- und Hybrid-Methoden durchgeführt
- **RAGAS-basierte Evaluation**: Ausschließlich RAGAS-Metriken (Faithfulness, Answer Relevancy) - keine heuristischen Fallbacks
- **Observability**: Vollständige OpenTelemetry-Integration mit pro-Method-Tracing-Spans, Prometheus-Metriken, Tempo und Grafana

---

## Schnellstart

### Voraussetzungen

- Docker und Docker Compose
- Python 3.9+ (bei lokaler Ausführung)
- Neo4j Datenbank
- Ollama mit erforderlichen Modellen

### Ausführung mit Docker Compose

```bash
# Alle Services starten
docker-compose up -d

# Service-Status prüfen
docker-compose ps

# Logs anzeigen
docker-compose logs -f app
```

Die API ist verfügbar unter `http://localhost:5000`.

### Grundlegende Verwendung

```python
import httpx

async with httpx.AsyncClient() as client:
    async with client.stream(
        "GET",
        "http://localhost:5000/verification/stream",
        params={
            "question": "Was ist das Thema?",
            "language": "de",
            "chat_id": "test-1"
        }
    ) as response:
        async for line in response.aiter_lines():
            if line.startswith("data:"):
                data = json.loads(line[5:])
                print(data)
```

---

## Architektur

### System-Übersicht

```mermaid
%%{init: {
  "theme": "base",
  "themeVariables": {
    "primaryColor": "#ffffff",
    "secondaryColor": "#ffffff",
    "tertiaryColor": "#ffffff",
    "primaryBorderColor": "#000000",
    "secondaryBorderColor": "#000000",
    "tertiaryBorderColor": "#000000",
    "primaryTextColor": "#000000",
    "secondaryTextColor": "#000000",
    "tertiaryTextColor": "#000000",
    "lineColor": "#000000",
    "fontFamily": "Arial",
    "clusterBkg": "#ffffff",
    "clusterBorder": "#000000"
  }
}}%%
graph TB
subgraph "Client Layer"
    Client[Client Anwendungen<br/>Web/API Clients]
end
subgraph "API Layer"
    FastAPI[FastAPI Application<br/>Port: 5000]
    Semaphore[Request Semaphore<br/>Sequential Control]
    Router[API Router<br/>/verification/stream]
end
subgraph "Orchestration Layer"
    LangGraph[LangGraph Pipeline<br/>State Graph]
    StateGraph[State Graph Nodes<br/>retrieve, generate, check_hallucination,<br/>grade_answer, compute_ragas]
end
subgraph "Retrieval Layer"
    VectorRet[Vector Retriever<br/>Semantische Suche]
    GraphRet[Graph Retriever<br/>Graph-Traversierung]
    HybridRet[Hybrid Retriever<br/>Kombiniert Methoden]
end
subgraph "Generation Layer"
    LLMGen[LLM Generator<br/>gemma3:4b]
    PromptBuilder[Prompt Builder<br/>Context Formatting]
end
subgraph "Evaluation Layer"
    HallucinationCheck[Hallucination Checker<br/>Sentence-level Grounding]
    AnswerGrader[Answer Grader<br/>gemma3:12b]
    RAGASEval[RAGAS Evaluator<br/>Faithfulness, Relevancy]
end
subgraph "Data Layer"
    Neo4j[(Neo4j Graph Database<br/>- Chunks<br/>- Entities<br/>- Relations<br/>- Vector Indexes)]
end
subgraph "LLM Services"
    Ollama[Ollama Service<br/>- gemma3:4b Generation<br/>- gemma3:12b Evaluation<br/>- bge-m3 Embeddings]
end
subgraph "Observability Stack"
    OTEL[OpenTelemetry<br/>Tracing & Metrics]
    Prometheus[Prometheus<br/>Metrics Storage]
    Tempo[Tempo<br/>Distributed Tracing]
    Grafana[Grafana<br/>Visualization]
end
Client -->|HTTP/SSE| FastAPI
FastAPI --> Semaphore
Semaphore --> Router
Router --> LangGraph
LangGraph --> StateGraph
StateGraph --> VectorRet
StateGraph --> GraphRet
StateGraph --> HybridRet
StateGraph --> LLMGen
StateGraph --> HallucinationCheck
StateGraph --> AnswerGrader
StateGraph --> RAGASEval
VectorRet --> Neo4j
GraphRet --> Neo4j
HybridRet --> Neo4j
LLMGen --> Ollama
PromptBuilder --> LLMGen
HallucinationCheck --> Ollama
AnswerGrader --> Ollama
RAGASEval --> Ollama
VectorRet --> Ollama
GraphRet --> Ollama
HybridRet --> Ollama
LangGraph --> OTEL
FastAPI --> OTEL
OTEL --> Prometheus
OTEL --> Tempo
Prometheus --> Grafana
Tempo --> Grafana
```

### Ingestion-Pipeline

```mermaid
%%{init: {
  "theme": "base",
  "themeVariables": {
    "primaryColor": "#ffffff",
    "secondaryColor": "#ffffff",
    "tertiaryColor": "#ffffff",
    "primaryBorderColor": "#000000",
    "secondaryBorderColor": "#000000",
    "tertiaryBorderColor": "#000000",
    "primaryTextColor": "#000000",
    "secondaryTextColor": "#000000",
    "tertiaryTextColor": "#000000",
    "lineColor": "#000000",
    "actorBorder": "#000000",
    "actorBkg": "#ffffff",
    "signalColor": "#000000",
    "signalTextColor": "#000000",
    "noteBorderColor": "#000000",
    "noteBkgColor": "#ffffff",
    "activationBorderColor": "#000000",
    "activationBkgColor": "#ffffff",
    "fontFamily": "Arial"
  }
}}%%
sequenceDiagram
    participant PDF as PDF Dokument
    participant System as Ingestion-Pipeline
    participant LLM as Ollama LLM<br/>(Extraction & Enrichment)
    participant Neo4j as Neo4j Graphdatenbank
    PDF->>System: Import der PDF-Quelle
    System->>System: Segmentierung in semantische Chunks
    System->>LLM: Entity- und Relations-Extraktion<br/>aus den Chunks
    LLM-->>System: Extrahierte Entities + initiale Relationen
    System->>LLM: Kontextuelle Anreicherung<br/>der identifizierten Entities
    LLM-->>System: Angereicherte Entities<br/>mit strukturierten Attributen
    System->>Neo4j: Persistierung von Entities<br/>und Relationen im Wissensgraphen
    System->>Neo4j: Verknüpfung der Chunks<br/>mit den Graphknoten
    Neo4j-->>PDF: Vollständig aufgebauter<br/>domänenspezifischer Wissensgraph
```

### QA-Pipeline

```mermaid
%%{init: {
  "theme": "base",
  "themeVariables": {
    "primaryColor": "#ffffff",
    "secondaryColor": "#ffffff",
    "tertiaryColor": "#ffffff",
    "primaryBorderColor": "#000000",
    "secondaryBorderColor": "#000000",
    "tertiaryBorderColor": "#000000",
    "primaryTextColor": "#000000",
    "secondaryTextColor": "#000000",
    "tertiaryTextColor": "#000000",
    "lineColor": "#000000",
    "actorBorder": "#000000",
    "actorBkg": "#ffffff",
    "signalColor": "#000000",
    "signalTextColor": "#000000",
    "noteBorderColor": "#000000",
    "noteBkgColor": "#ffffff",
    "activationBorderColor": "#000000",
    "activationBkgColor": "#ffffff",
    "fontFamily": "Arial"
  }
}}%%
sequenceDiagram
    participant U as User
    participant API as QA API<br/>(LangGraph)
    participant RET as Neo4j Vector/Graph<br/>Retriever
    participant LLM as Ollama<br/>(gemma3:4b)
    participant RAGAS as RAGAS Eval<br/>(gemma3:4b, gemma3:12b)
    participant OTel as OTel Collector
    participant J as Tempo
    participant M as Metrics<br/>(Prometheus/Grafana)
    U->>API: Frage stellen
    activate API
    API->>OTel: Root-Span start (trace_id)
    activate OTel
    API->>RET: similarity_search_with_score(k)
    activate RET
    RET->>RET: Vector Search / Graph Traversal
    RET-->>API: Dokumente + Scores
    deactivate RET
    API->>LLM: generate_structured_output(AnswerResult)
    activate LLM
    LLM-->>API: Antwort + Token-Metadaten
    deactivate LLM
    API->>RAGAS: evaluate(SingleTurnSample)<br/>Faithfulness + Answer Relevancy
    activate RAGAS
    RAGAS->>RAGAS: Faithfulness (gemma3:4b)
    RAGAS->>RAGAS: Answer Relevancy (gemma3:12b)
    RAGAS-->>API: Scores (faithfulness, answer_relevancy)
    deactivate RAGAS
    API->>OTel: Spans + Metriken (Tokens, Latenzen, Scores)
    OTel->>J: Traces (OTLP)
    activate J
    OTel->>M: Metriken (OTLP)
    activate M
    deactivate OTel
    API-->>U: Antwort zurück
    deactivate API
```

### Pipeline-Fluss

```mermaid
%%{init: {
  "theme": "base",
  "themeVariables": {
    "primaryColor": "#ffffff",
    "secondaryColor": "#ffffff",
    "tertiaryColor": "#ffffff",
    "primaryBorderColor": "#000000",
    "secondaryBorderColor": "#000000",
    "tertiaryBorderColor": "#000000",
    "primaryTextColor": "#000000",
    "secondaryTextColor": "#000000",
    "tertiaryTextColor": "#000000",
    "lineColor": "#000000",
    "clusterBkg": "#ffffff",
    "clusterBorder": "#000000",
    "fontFamily": "Arial"
  }
}}%%
flowchart TD
    Start([Benutzer stellt Frage]) --> API[FastAPI Endpoint<br/>/verification/stream]
    API --> Semaphore{Sequential Processing<br/>Semaphore}
    Semaphore --> InitState[Initialisiere GraphState<br/>mit Frage, Sprache, Chat-ID]
    InitState --> Retrieve[Retrieve Node<br/>Parallele Retrieval]
    Retrieve --> VectorRet[Vector Retrieval<br/>Semantische Suche]
    Retrieve --> GraphRet[Graph Retrieval<br/>Graph-Traversierung]
    Retrieve --> HybridRet[Hybrid Retrieval<br/>Kombiniert beide Methoden]
    VectorRet --> Gen[Generate Node]
    GraphRet --> Gen
    HybridRet --> Gen
    Gen --> GenVector[Generiere Vector Antwort]
    Gen --> GenGraph[Generiere Graph Antwort]
    Gen --> GenHybrid[Generiere Hybrid Antwort]
    GenVector --> CheckHall[Check Hallucination Node]
    GenGraph --> CheckHall
    GenHybrid --> CheckHall
    CheckHall --> CheckVector[Prüfe Vector Halluzinationen]
    CheckHall --> CheckGraph[Prüfe Graph Halluzinationen]
    CheckHall --> CheckHybrid[Prüfe Hybrid Halluzinationen]
    CheckVector --> Grade[Grade Answer Node]
    CheckGraph --> Grade
    CheckHybrid --> Grade
    Grade --> GradeVector[Bewerte Vector Antwort]
    Grade --> GradeGraph[Bewerte Graph Antwort]
    Grade --> GradeHybrid[Bewerte Hybrid Antwort]
    GradeVector --> Routing{Fehlende Aspekte?}
    GradeGraph --> Routing
    GradeHybrid --> Routing
    Routing -->|Ja| HandleMissing[Handle Missing Aspects<br/>Erweitere Prompt]
    Routing -->|Nein| ComputeRAGAS[Compute RAGAS Node]
    HandleMissing --> Gen
    ComputeRAGAS --> RAGASVector[Berechne RAGAS für Vector]
    ComputeRAGAS --> RAGASGraph[Berechne RAGAS für Graph]
    ComputeRAGAS --> RAGASHybrid[Berechne RAGAS für Hybrid]
    RAGASVector --> Stream[Stream Ergebnisse<br/>via SSE]
    RAGASGraph --> Stream
    RAGASHybrid --> Stream
    Stream --> End([Antwort an Benutzer])
```

---

## Installation & Setup

### Umgebungs-Setup

1. **Repository klonen** (falls zutreffend)

2. **Umgebungsvariablen konfigurieren**:

```bash
# Neo4j Konfiguration
export NEO4J_URI="bolt://localhost:7687"
export NEO4J_USERNAME="neo4j"
export NEO4J_PASSWORD="password"

# Ollama Konfiguration
export OLLAMA_BASE_URL="http://localhost:11434"

# OpenTelemetry Konfiguration
export OTEL_CONNECTOR_HOST="localhost"
export OTEL_CONNECTOR_PORT="4318"
```

3. **Python-Abhängigkeiten installieren**:

```bash
pip install -r requirements.txt
```

### Docker Setup

Die `docker-compose.yaml` Datei enthält alle notwendigen Services:

- **app**: Haupt-FastAPI-Anwendung
- **neo4j**: Graph-Datenbank
- **ollama**: LLM-Service
- **otel-collector**: OpenTelemetry Collector
- **prometheus**: Metriken-Speicher
- **tempo**: Distributed Tracing
- **grafana**: Visualisierungs-Dashboard

### Neo4j Setup

1. **Neo4j starten**:
```bash
docker-compose up -d neo4j
```

2. **Neo4j Browser öffnen**: `http://localhost:7474`
   - Benutzername: `neo4j`
   - Passwort: `password`

3. **Indizes erstellen** (wird automatisch von der Anwendung behandelt):
   - Vector-Index für Chunks
   - Vector-Index für Entities
   - Volltext-Indizes

### Ollama Setup

1. **Ollama starten**:
```bash
docker-compose up -d ollama
```

2. **Erforderliche Modelle pullen**:
```bash
docker exec -it ollama ollama pull gemma3:4b
docker exec -it ollama ollama pull gemma3:12b
```

3. **Modelle verifizieren**:
```bash
docker exec -it ollama ollama list
```

### Daten-Ingestion

PDFs über die API hochladen:

```python
import httpx

async with httpx.AsyncClient() as client:
    with open("document.pdf", "rb") as f:
        response = await client.post(
            "http://localhost:5000/verification/upload",
            files={"file": f}
        )
    print(response.json())
```

Oder den Ingestion-Endpunkt verwenden:

```bash
curl -X POST "http://localhost:5000/verification/stream-ingestion?filename=document.pdf"
```

---

## API-Dokumentation

### Basis-URL

```
http://localhost:5000/verification
```

### Endpunkte

#### 1. Stream-Frage (SSE)

**Endpunkt**: `GET /stream`

**Beschreibung**: Verarbeitet eine Frage durch die RAG-Pipeline und streamt Ergebnisse via Server-Sent Events.

**Parameter**:
- `question` (str, erforderlich): Die Benutzerfrage
- `language` (str, erforderlich): Zielsprache (z.B. "de", "en")
- `chat_id` (str, erforderlich): Eindeutiger Identifikator für die Konversation

**Antwortformat**: Server-Sent Events (SSE)

**Beispiel**:
```python
async with httpx.AsyncClient() as client:
    async with client.stream(
        "GET",
        "http://localhost:5000/verification/stream",
        params={
            "question": "Was ist das Hauptthema?",
            "language": "de",
            "chat_id": "chat-123"
        }
    ) as response:
        async for line in response.aiter_lines():
            if line.startswith("data:"):
                data = json.loads(line[5:])
```

#### 2. PDF hochladen

**Endpunkt**: `POST /upload`

**Beschreibung**: Lädt ein PDF-Dokument für die Ingestion in die Wissensbasis hoch.

**Anfrage**: Multipart-Form-Daten mit `file` Feld

**Antwort**:
```json
{
  "status": "uploaded",
  "filename": "document.pdf"
}
```

#### 3. PDFs auflisten

**Endpunkt**: `GET /pdfs`

**Beschreibung**: Listet alle hochgeladenen PDF-Dokumente auf.

**Antwort**:
```json
{
  "files": ["document1.pdf", "document2.pdf"]
}
```

#### 4. PDF abrufen

**Endpunkt**: `GET /pdf/{filename}`

**Beschreibung**: Ruft ein gespeichertes PDF-Datei ab.

**Parameter**:
- `filename` (Pfad-Parameter): Name der PDF-Datei

**Antwort**: PDF-Datei-Stream

#### 5. PDF löschen

**Endpunkt**: `DELETE /pdf/{filename}`

**Beschreibung**: Löscht ein PDF und seine zugehörigen Daten aus Neo4j.

**Parameter**:
- `filename` (Pfad-Parameter): Name der PDF-Datei

**Antwort**:
```json
{
  "status": "deleted",
  "filename": "document.pdf"
}
```

#### 6. Stream-Ingestion

**Endpunkt**: `GET /stream-ingestion`

**Beschreibung**: Ingestion eines PDFs mit Fortschritts-Updates.

**Parameter**:
- `filename` (str, erforderlich): Name der zu verarbeitenden PDF-Datei

**Antwort**: Server-Sent Events mit Fortschritts-Updates

#### 7. Status

**Endpunkt**: `GET /status`

**Beschreibung**: Ruft den Ingestion-Status für alle PDFs ab.

**Antwort**:
```json
[
  {
    "name": "document.pdf",
    "embedded": true
  }
]
```

---

## Retrieval-Methoden

Das System implementiert drei verschiedene Retrieval-Strategien:

### 1. Vector Retrieval

**Klasse**: `VectorRetriever` (`services/retrievers.py`)

**Methode**: Reine Vector-Ähnlichkeitssuche über `Chunk`-Knoten mit Embeddings.

**Funktionsweise**:
1. Embeddet die Anfrage mit dem konfigurierten Embedding-Modell
2. Führt Cosinus-Ähnlichkeitssuche im Neo4j-Vector-Index durch
3. Gibt die Top-k Chunks nach Ähnlichkeit zurück

**Anwendungsfall**: Schnelle semantische Suche über Dokument-Chunks.

### 2. Graph Traversal Retrieval

**Klasse**: `GraphTraversalRetriever` (`services/retrievers.py`)

**Methode**: Graph-basierte Traversierung ausgehend von Entitäten.

**Funktionsweise**:
1. Findet Seed-Entitäten über Entity-Vector-Suche
2. Traversiert den Graphen von diesen Entitäten:
   - Findet direkt verbundene Entitäten
   - Findet Nachbar-Entitäten über Beziehungen
   - Sammelt Chunks, die mit diesen Entitäten verbunden sind
3. Gibt Entitäten und zugehörige Chunks zurück

**Anwendungsfall**: Nutzung der Wissensgraphen-Struktur für beziehungsbasierte Abfragen.

### 3. Hybrid Retrieval

**Klasse**: `HybridRetriever` (`services/retrievers.py`)

**Methode**: Kombiniert mehrere Retrieval-Strategien.

**Funktionsweise**:
1. **Schritt 1**: Vector-Suche über Chunks (top-k)
2. **Schritt 2**: Graph-Traversierung von abgerufenen Chunks:
   - Findet Entitäten verknüpft über `FROM_CHUNK`-Beziehungen
   - Findet Nachbar-Entitäten über nicht-lexikalische Beziehungen
   - Sammelt zusätzliche Chunks von Nachbar-Entitäten
3. **Schritt 3**: Unabhängige Entity-Vector-Suche
4. **Schritt 4**: Optionale Bildsuche

**Anwendungsfall**: Umfassendes Retrieval kombiniert semantische und strukturelle Informationen.

### Vergleich

| Methode | Geschwindigkeit | Abdeckung | Graph-Struktur | Beste für |
|--------|----------------|-----------|----------------|-----------|
| Vector | Schnell | Mittel | Nein | Direkte semantische Treffer |
| Graph | Mittel | Hoch | Ja | Beziehungsbasierte Abfragen |
| Hybrid | Langsamer | Höchste | Ja | Umfassendes Retrieval |

---

## Evaluations-Framework

Das Evaluations-Framework verwendet ausschließlich RAGAS-Metriken für die Evaluation von Antwortqualität. Alle Metriken werden in der Haupt-Pipeline über den `compute_ragas`-Knoten berechnet, der nach allen anderen Schritten (retrieve, generate, check_hallucination, grade_answer) läuft.

### RAGAS-Metriken

Das System verwendet ausschließlich RAGAS-Metriken für die Evaluation:

**Verfügbare Metriken**:
- **Faithfulness**: Prüft, ob die generierte Antwort im abgerufenen Kontext verankert ist
  - Verwendet `gemma3:4b` Modell über RAGAS Faithfulness-Metrik
  - Bewertet die Verankerung jeder Aussage im Kontext
  
- **Answer Relevancy**: Bewertet, wie relevant die Antwort zur ursprünglichen Frage ist
  - Verwendet `gemma3:12b` Modell über RAGAS ResponseRelevancy-Metrik
  - LLM-basierte Bewertung der Relevanz

**Konfiguration**:
- RAGAS verwendet den Haupt-Ollama-Endpunkt (`OLLAMA_BASE_URL`)
- Faithfulness-Metrik verwendet `gemma3:4b` Modell
- Answer Relevancy verwendet `gemma3:12b` Modell
- Keine heuristischen Fallbacks - nur RAGAS-Metriken werden verwendet

**Wichtige Hinweise**:
- Wenn RAGAS-Evaluation fehlschlägt, werden keine Fallback-Scores berechnet
- Leere Ergebnisse werden zurückgegeben, wenn RAGAS nicht ausgeführt werden kann
- Alle Metriken werden pro Retrieval-Methode (vector, graph, hybrid) berechnet

---

## Konfiguration

### Anwendungs-Konfiguration

**Datei**: `config/config.py`

```python
PORT = 5000
```

### Initialisierungs-Konfiguration

**Datei**: `config/init_things.py`

Wichtige Konfigurationen:
- **Neo4j-Verbindung**: URI, Benutzername, Passwort
- **Ollama-Modelle**: Basis-URL, Modellnamen
- **Embedding-Modell**: Modell-Konfiguration
- **LLM-Clients**: Timeout-Einstellungen, Modellauswahl

### Docker Compose Konfiguration

**Datei**: `docker-compose.yaml`

Wichtige Services:
- **app**: Hauptanwendung (Port 5000)
- **neo4j**: Graph-Datenbank (Ports 7474, 7687)
- **ollama**: LLM-Service (Port 11434)
- **prometheus**: Metriken (Port 9090)
- **grafana**: Dashboards (Port 3000)
- **tempo**: Tracing (Port 3200)

---

## Datenfluss & Zustandsverwaltung

### State Graph

Die Pipeline verwendet das LangGraph State-Graph-Muster:

```python
workflow = StateGraph(GraphState)
workflow.set_entry_point("retrieve")

workflow.add_node("retrieve", parallel_retrieve)
workflow.add_node("generate", generate)
workflow.add_node("check_hallucination", check_hallucination)
workflow.add_node("grade_answer", grade_answer)
workflow.add_node("compute_ragas", compute_ragas)
```

### Zustandsübergänge

```
[retrieve] 
    ├─> docs_found ──> [generate]
    ├─> rephrase ──> [handle_no_docs] ──> [retrieve]
    └─> no_knowledge ──> [generate]

[generate] ──> [check_hallucination]

[check_hallucination] ──> [grade_answer]

[grade_answer]
    ├─> no_missing ──> [compute_ragas] ──> [END]
    ├─> missing_detected ──> [handle_missing_aspects] ──> [generate]
    ├─> max retries ──> [compute_ragas] ──> [END]
    └─> error ──> [compute_ragas] ──> [END]

[compute_ragas] ──> [END]
```

---

## Einschränkungen

### Performance-Einschränkungen

#### Sequenzielle Verarbeitung
- **Einzelne Request-Verarbeitung**: Die API verarbeitet nur eine Anfrage zur Zeit mit `asyncio.Semaphore(1)`, was den Durchsatz begrenzt, aber deterministische Ergebnisse gewährleistet
- **Sequenzielle Pipeline-Stufen**: Alle Retrieval-Methoden, Generierungsaufgaben und Evaluationsschritte führen sequenziell aus (nicht parallel), was zu längeren Gesamtverarbeitungszeiten führt
- **Auswirkung**: Typische Request-Verarbeitungszeit liegt zwischen 30-120 Sekunden je nach Komplexität der Frage und abgerufenem Kontext

### Retrieval-Methoden-Einschränkungen

#### Vector Retrieval
- **Nur semantische Ähnlichkeit**: Verlässt sich ausschließlich auf semantische Ähnlichkeit, kann relevante Informationen mit unterschiedlicher Terminologie verpassen
- **Keine Graph-Struktur**: Nutzt keine Beziehungen im Wissensgraphen

#### Graph Traversal Retrieval
- **Graph-Struktur-Abhängigkeit**: Erfordert gut strukturierten Wissensgraphen mit aussagekräftigen Beziehungen
- **Seed-Entity-Genauigkeit**: Leistung hängt von genauer Seed-Entity-Auswahl über Vector-Suche ab
- **Langsamere Performance**: Graph-Traversierung ist langsamer als Vector-Suche (5-10 Sekunden vs. 2-5 Sekunden)

#### Hybrid Retrieval
- **Computational Cost**: Teuerste Methode aufgrund mehrerer Retrieval-Stufen
- **Redundanz**: Kann doppelte oder redundante Informationen aus verschiedenen Quellen abrufen
- **Längste Verarbeitungszeit**: Nimmt typischerweise 10-20 Sekunden nur für das Retrieval

---

## Fehlerbehebung

### Häufige Probleme

#### 1. Neo4j-Verbindungsfehler

**Symptom**: Kann nicht zu Neo4j verbinden

**Lösung**:
```bash
# Prüfen ob Neo4j läuft
docker-compose ps neo4j

# Verbindung prüfen
docker exec -it neo4j cypher-shell -u neo4j -p password

# Umgebungsvariablen verifizieren
echo $NEO4J_URI
```

#### 2. Strukturierte Ausgabe-Decode-Fehler

**Symptom**: `structured output decode failed` bei Bewertung

**Lösung**: Falls Probleme bestehen:
- Prüfen ob Ollama-Modell antwortet: `curl http://localhost:11434/api/generate`
- Verifizieren dass Modell strukturierte Ausgabe unterstützt
- Logs prüfen für detaillierte Fehler: `docker-compose logs app`
- System verwendet Standardwerte bei Fehlern (z.B. "yes" für binary_score)

#### 3. RAGAS-Evaluation-Fehler

**Symptom**: RAGAS-Scores fehlen in den Ergebnissen

**Lösung**:
- Prüfen ob beide Modelle verfügbar sind: `gemma3:4b` (Faithfulness) und `gemma3:12b` (Answer Relevancy)
- Verifizieren dass Kontexte vorhanden sind (RAGAS benötigt abgerufene Dokumente)
- Logs prüfen für RAGAS-Fehler: `docker-compose logs app | grep RAGAS`
- **Wichtig**: System gibt leere Ergebnisse zurück statt Fallback-Scores - dies ist beabsichtigt

### Debugging

#### Service-Gesundheit prüfen

```bash
# Alle Services
docker-compose ps

# Spezifische Service-Logs
docker-compose logs -f app
docker-compose logs -f neo4j
docker-compose logs -f ollama
```

#### Daten in Neo4j verifizieren

```cypher
// Dokumente prüfen
MATCH (d:Document) RETURN d.name, d.uploaded_at LIMIT 10;

// Chunks prüfen
MATCH (c:Chunk) RETURN count(c);

// Entitäten prüfen
MATCH (e:Entity) RETURN count(e);
```

#### API-Endpunkte testen

```bash
# Health Check
curl http://localhost:5000/verification/status

# PDFs auflisten
curl http://localhost:5000/verification/pdfs
```

### Monitoring

- **Grafana**: `http://localhost:3000` (admin/admin)
- **Prometheus**: `http://localhost:9090`
- **Tempo**: `http://localhost:3200`
- **Neo4j Browser**: `http://localhost:7474`

---

## Zusätzliche Ressourcen

### Code-Struktur

```
.
├── api/                    # FastAPI-Anwendung
│   ├── app.py             # API-Endpunkte
│   └── auth.py            # Authentifizierung
├── config/                # Konfiguration
│   ├── config.py         # App-Konfiguration
│   └── init_things.py    # Initialisierung
├── services/              # Kern-Services
│   ├── graph.py          # LangGraph-Pipeline
│   ├── steps.py          # Pipeline-Schritte
│   ├── retrievers.py     # Retrieval-Methoden
│   ├── ragas_eval.py     # RAGAS-Evaluation
│   ├── llm_api.py        # Ollama-Client
│   └── Observability/    # Telemetrie
└── main.py               # Anwendungs-Einstiegspunkt
```

### Wichtige Dateien

- **Pipeline-Definition**: `services/graph.py`
- **Retrieval-Logik**: `services/retrievers.py`
- **Generierungs-Logik**: `services/steps.py` (generate-Funktion)
- **Evaluations-Logik**: `services/steps.py` (check_hallucination, grade_answer, compute_ragas)
- **RAGAS-Evaluation**: `services/ragas_eval.py` (RAGAS-Metriken)
- **Zustands-Schema**: `services/state.py`

---

## Lizenz

Dieses Projekt ist Teil eines Masterarbeit-Forschungsprojekts.

---

## Kontakt

Für Fragen oder Probleme im Zusammenhang mit diesem Forschungsprojekt, bitte auf die Thesisdokumentation verweisen.

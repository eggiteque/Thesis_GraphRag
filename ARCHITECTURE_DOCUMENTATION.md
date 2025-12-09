# Architektur und Implementierung eines Multi-Method Retrieval-Augmented Generation Systems

## Zusammenfassung

Dieses Dokument präsentiert einen umfassenden architektonischen Überblick über ein Retrieval-Augmented Generation (RAG) System, das für Frage-Antwort-Anwendungen entwickelt wurde. Das System implementiert drei verschiedene Retrieval-Strategien—Vektor-Ähnlichkeitssuche, Graph-Traversierung und hybride Ansätze—kombiniert mit Large Language Model (LLM)-basierter Antwortgenerierung, Qualitätsbewertungsmechanismen und umfassenden Evaluierungsframeworks. Die Architektur nutzt moderne Software-Engineering-Praktiken einschließlich zustandsbasierter Workflow-Orchestrierung, verteiltem Tracing und sequenzieller Verarbeitungsgarantien, um deterministische und reproduzierbare Evaluierungsergebnisse zu gewährleisten. Dieses Dokument beschreibt die Komponenten des Systems, Designentscheidungen, Tool-Auswahl-Rationale und Implementierungsdetails.

---

## 1. Einführung

### 1.1 System-Überblick

Das vorgestellte RAG-System repräsentiert einen Multi-Method-Ansatz für Informationsretrieval und Antwortgenerierung, entwickelt, um die Limitierungen von Single-Strategy-Retrieval-Systemen zu adressieren. Im Gegensatz zu traditionellen RAG-Implementierungen, die sich ausschließlich auf Vektor-Ähnlichkeitssuche verlassen, integriert dieses System drei komplementäre Retrieval-Methoden, die jeweils für verschiedene Aspekte des Informationszugriffs optimiert sind: semantische Ähnlichkeit (Vektor-Retrieval), strukturelle Beziehungen (Graph-Traversierung) und umfassende Abdeckung (Hybrid-Retrieval).

### 1.2 Design-Philosophie

Die Systemarchitektur folgt mehreren wichtigen Designprinzipien:

1. **Modularität**: Jede Retrieval-Methode ist als unabhängige, komponierbare Komponente implementiert
2. **Beobachtbarkeit**: Umfassendes Tracing und Metriken-Sammlung in jeder Pipeline-Stufe
3. **Determinismus**: Sequenzielle Verarbeitung gewährleistet reproduzierbare Evaluierungsergebnisse
4. **Erweiterbarkeit**: Zustandsbasierte Architektur ermöglicht einfache Hinzufügung neuer Retrieval-Methoden oder Evaluierungsmetriken
5. **Trennung der Belange**: Evaluierungsmetriken (RAGAS) werden separat von der Hauptpipeline berechnet, um die Performance zu optimieren

### 1.3 Umfang und Ziele

Dieses Dokument bietet eine detaillierte technische Beschreibung von:
- Der Gesamt-Systemarchitektur und Komponenteninteraktionen
- Implementierung von drei verschiedenen Retrieval-Strategien
- Dem zustandsbasierten Workflow-Orchestrierungsmechanismus
- Qualitätsbewertungs- und Evaluierungsframeworks
- Beobachtbarkeits- und Monitoring-Infrastruktur
- Tool-Auswahl und Konfigurations-Rationale

---

## 2. Systemarchitektur

### 2.1 High-Level-Architektur

Das System folgt einem geschichteten Architekturmuster mit klarer Trennung zwischen API-Schicht, Business-Logic-Schicht, Datenzugriffsschicht und Infrastrukturservices. Die Architektur kann wie folgt konzeptualisiert werden:

```
┌─────────────────────────────────────────────────────────────┐
│                    Client-Anwendungen                       │
└───────────────────────────┬─────────────────────────────────┘
                            │ HTTP/SSE
┌───────────────────────────▼─────────────────────────────────┐
│              FastAPI-Anwendungsschicht                       │
│  ┌──────────────────────────────────────────────────────┐  │
│  │         Request-Semaphor (Sequenzielle Kontrolle)     │  │
│  └──────────────────────────────────────────────────────┘  │
│  ┌──────────────────────────────────────────────────────┐  │
│  │         LangGraph-Pipeline-Orchestrierung             │  │
│  │  retrieve → generate → check_hallucination →         │  │
│  │  grade_answer → compute_ragas                         │  │
│  └──────────────────────────────────────────────────────┘  │
└───────┬───────────────────────┬───────────────────────────┘
        │                       │
        ▼                       ▼
┌───────────────┐      ┌──────────────────┐
│   Neo4j       │      │     Ollama       │
│  Graph-DB     │      │    LLM-Service   │
│               │      │                  │
│ - Chunks      │      │ - gemma3:4b      │
│ - Entities    │      │ - gemma3:12b     │
│ - Relations   │      │ - bge-m3         │
│ - Embeddings  │      │                  │
└───────────────┘      └──────────────────┘
        │
        ▼
┌──────────────────────────────────────────┐
│      OpenTelemetry-Infrastruktur         │
│  - Prometheus (Metriken)                  │
│  - Tempo (Verteiltes Tracing)           │
│  - Grafana (Visualisierung)                │
└──────────────────────────────────────────┘
```

### 2.2 Komponentenarchitektur

#### 2.2.1 API-Schicht

Die API-Schicht ist mit FastAPI implementiert, einem modernen Python-Web-Framework, das asynchrone Request-Verarbeitung und automatische API-Dokumentation bietet. Der primäre Endpunkt (`/verification/stream`) implementiert Server-Sent Events (SSE) für Echtzeit-Streaming von Pipeline-Ergebnissen.

**Wichtige Features:**
- **Sequenzielle Request-Verarbeitung**: Ein `asyncio.Semaphore(1)` stellt sicher, dass nur eine RAG-Anfrage gleichzeitig verarbeitet wird, um gleichzeitige Ausführung zu verhindern, die zu nicht-deterministischen Ergebnissen führen könnte
- **Streaming-Response**: Ergebnisse werden inkrementell gestreamt, wenn jede Pipeline-Stufe abgeschlossen ist, und bieten sofortiges Feedback an Clients
- **Fehlerbehandlung**: Umfassende Exception-Behandlung mit strukturierten Fehlerantworten
- **Trace-ID-Propagierung**: Jede Anfrage erhält eine eindeutige OpenTelemetry-Trace-ID, die durch alle Pipeline-Stufen propagiert wird

**Implementierungsdetails:**
```python
REQUEST_SEMAPHORE = asyncio.Semaphore(1)

async def stream_question(...):
    async with REQUEST_SEMAPHORE:
        # Verarbeite einzelne Anfrage sequenziell
        async for msg, metadata in graph.astream(state, stream_mode="messages"):
            # Stream Ergebnisse inkrementell
```

#### 2.2.2 Pipeline-Orchestrierungsschicht

Die Pipeline-Orchestrierung ist mit LangGraph implementiert, einer Bibliothek zum Erstellen zustandsbasierter, Multi-Actor-Anwendungen mit LLMs. LangGraph bietet eine deklarative Möglichkeit, Workflows als Zustandsgraphen zu definieren, wobei Knoten Verarbeitungsschritte repräsentieren und Kanten Zustandsübergänge repräsentieren.

**Zustandsgraph-Struktur:**
- **Knoten**: Diskrete Verarbeitungsschritte (retrieve, generate, check_hallucination, grade_answer)
- **Kanten**: Zustandsübergänge basierend auf Routing-Entscheidungen
- **Bedingtes Routing**: Dynamische Pfadauswahl basierend auf Evaluierungsergebnissen

**Zustandsverwaltung:**
Die Pipeline verwendet ein `GraphState` TypedDict, das als gemeinsamer Speicherplatz für alle Pipeline-Stufen dient. Dieses Zustandsobjekt trägt:
- Eingabeparameter (Frage, Sprache, Chat-ID)
- Zwischenergebnisse (abgerufene Dokumente, generierte Antworten)
- Evaluierungsergebnisse (Halluzinations-Scores, Bewertungen)
- Kontrollflussinformationen (Routing-Entscheidungen, Wiederholungszähler)

#### 2.2.3 Retrieval-Schicht

Die Retrieval-Schicht implementiert drei verschiedene Retrieval-Strategien, die jeweils für verschiedene Informationszugriffsmuster optimiert sind. Alle Retriever folgen einem gemeinsamen Interface-Muster, akzeptieren einen Query-String und geben eine Liste von `Document`-Objekten zurück.

**Gemeinsames Interface:**
```python
async def retrieve(query: str, top_k: Optional[int] = None) -> List[Document]
```

**Dokumentstruktur:**
Jedes abgerufene Dokument enthält:
- `page_content`: Den Textinhalt
- `metadata`: Strukturierte Informationen einschließlich Quelldatei, Seitennummern, Ähnlichkeits-Scores, Retrieval-Methoden-Identifikatoren

### 2.3 Datenfluss-Architektur

Das System implementiert ein unidirektionales Datenflussmuster, bei dem der Zustand durch die Pipeline-Stufen fließt:

1. **Eingabe-Stufe**: Benutzerfrage wird empfangen und initialer Zustand wird erstellt
2. **Retrieval-Stufe**: Drei Retrieval-Methoden werden sequenziell ausgeführt und füllen methodenspezifische Dokumentlisten
3. **Generierungs-Stufe**: Drei Antworten werden sequenziell generiert, eine pro Retrieval-Methode
4. **Evaluierungs-Stufe**: Jede Antwort wird unabhängig auf Halluzinationen und Qualität evaluiert
5. **Ausgabe-Stufe**: Alle Ergebnisse werden aggregiert und an den Client gestreamt

**Zustandspropagierung:**
Der Zustand wird zwischen Stufen durch das `GraphState`-Objekt übergeben, das in jeder Stufe mutiert wird. Dieser Ansatz gewährleistet:
- Vollständige Nachverfolgbarkeit von Datentransformationen
- Möglichkeit zur Inspektion von Zwischenergebnissen
- Unterstützung für bedingtes Routing basierend auf Zustandswerten

---

## 3. Retrieval-Methoden

### 3.1 Vektor-Retrieval

#### 3.1.1 Architektur

Der `VectorRetriever` implementiert reine Vektor-Ähnlichkeitssuche über in Neo4j gespeicherte Dokumentchunks. Diese Methode nutzt dichte Vektor-Embeddings, um semantisch ähnliche Inhalte zu finden, ohne die Graphstruktur zu berücksichtigen.

#### 3.1.2 Implementierung

**Embedding-Modell:**
Das System verwendet das `bge-m3` Embedding-Modell, ein mehrsprachiges Embedding-Modell, das hochwertige Vektordarstellungen für deutschen Text generieren kann. Das Modell wird über LangChains `OllamaEmbeddings`-Wrapper aufgerufen, der mit dem Ollama-Service interagiert.

**Vektor-Index:**
Neo4js nativer Vektor-Index (`retrieval`) wird für effiziente Ähnlichkeitssuche verwendet. Der Index wird über `Chunk`-Knoten mit folgenden Eigenschaften erstellt:
- `embedding`: Die Vektordarstellung (typischerweise 1024 Dimensionen für bge-m3)
- `page_content`: Der Textinhalt
- `metadata`: Quelldatei, Seitennummern, Chunk-Identifikatoren

**Retrieval-Prozess:**
1. Query-Embedding: Die Benutzerfrage wird mit demselben Modell eingebettet
2. Ähnlichkeitssuche: Cosinus-Ähnlichkeitssuche wird im Vektor-Index durchgeführt
3. Top-k-Auswahl: Die k ähnlichsten Chunks werden abgerufen (Standard k=5)
4. Dokumentkonstruktion: Abgerufene Chunks werden in `Document`-Objekte mit angereicherten Metadaten eingewickelt

**Mathematische Grundlage:**
Die Ähnlichkeit zwischen Query-Vektor $\mathbf{q}$ und Chunk-Vektor $\mathbf{c}$ wird mit Cosinus-Ähnlichkeit berechnet:

$$\text{similarity}(\mathbf{q}, \mathbf{c}) = \frac{\mathbf{q} \cdot \mathbf{c}}{||\mathbf{q}|| \cdot ||\mathbf{c}||}$$

Die Top-k Chunks werden basierend auf absteigenden Ähnlichkeits-Scores ausgewählt.

#### 3.1.3 Vorteile und Limitierungen

**Vorteile:**
- Schnelles Retrieval (typischerweise 2-5 Sekunden)
- Semantisches Verständnis der Query-Intention
- Sprachunabhängig (funktioniert mit mehrsprachigen Embeddings)
- Keine Abhängigkeit von Graphstruktur

**Limitierungen:**
- Kann relevante Informationen verpassen, die nicht semantisch ähnlich sind
- Keine Nutzung struktureller Beziehungen
- Begrenzt auf direkte Ähnlichkeits-Matches

### 3.2 Graph-Traversierungs-Retrieval

#### 3.2.1 Architektur

Der `GraphTraversalRetriever` implementiert eine reine graphbasierte Retrieval-Strategie, die die Wissensgraphstruktur nutzt, um verwandte Informationen durch Entitätsbeziehungen zu finden. Im Gegensatz zum Vektor-Retrieval konzentriert sich diese Methode auf strukturelle Verbindungen anstatt auf semantische Ähnlichkeit.

#### 3.2.2 Implementierung

**Seed-Entitätsauswahl:**
Die Traversierung beginnt mit der Identifikation von Seed-Entitäten mittels Entitäts-Vektorsuche:
1. Die Query wird mit demselben Embedding-Modell eingebettet
2. Entitäts-Vektor-Ähnlichkeitssuche wird über `Entity`-Knoten durchgeführt
3. Top-k Entitäten (Standard k=5) werden als Traversierungs-Seeds ausgewählt

**Graph-Traversierung:**
Von den Seed-Entitäten aus führt das System eine Multi-Hop-Graph-Traversierung durch:

```cypher
MATCH (e:Entity:__KGBuilder__)
WHERE e.entity_id IN $seed_ids
OPTIONAL MATCH (e)-[r]->(e2:Entity:__KGBuilder__)
  WHERE type(r) <> 'FROM_CHUNK'
OPTIONAL MATCH (e2)-[:FROM_CHUNK]->(c:Chunk:__KGBuilder__)
RETURN collect(DISTINCT e) AS seed_entities,
       collect(DISTINCT e2) AS neighbor_entities,
       collect(DISTINCT c) AS related_chunks
```

**Traversierungsstrategie:**
- **Hop 1**: Direkte Beziehungen von Seed-Entitäten zu verbundenen Entitäten
- **Hop 2**: Beziehungen von verbundenen Entitäten zu ihren Nachbarn
- **Hop 3**: Chunks, die über `FROM_CHUNK`-Beziehungen mit Nachbar-Entitäten verbunden sind

**Entität-zu-Dokument-Konvertierung:**
Entitäten werden in `Document`-Objekte mit strukturierten Darstellungen konvertiert:
- Entitätsname und -typ
- Entitätsbeschreibung oder -zusammenfassung
- Beziehungsinformationen
- Verbundene Chunk-Referenzen

#### 3.2.3 Vorteile und Limitierungen

**Vorteile:**
- Nutzt strukturelle Beziehungen im Wissensgraphen
- Kann Informationen entdecken, die nicht direkt ähnlich zur Query sind
- Bietet entitätszentrierte Sicht auf Informationen
- Nützlich für beziehungsbasierte Queries

**Limitierungen:**
- Langsamer als Vektor-Retrieval (erfordert Graph-Traversierung)
- Abhängig von Graphstrukturqualität
- Kann irrelevante Informationen abrufen, wenn der Graph verrauscht ist
- Erfordert genaue Seed-Entitätsauswahl

### 3.3 Hybrid-Retrieval

#### 3.3.1 Architektur

Der `HybridRetriever` kombiniert mehrere Retrieval-Strategien, um umfassende Informationsabdeckung zu erreichen. Er integriert Vektorsuche, Graph-Traversierung, Entitätssuche und optionale Bildsuche in eine einheitliche Retrieval-Pipeline.

#### 3.3.2 Implementierung

**Multi-Stage-Retrieval-Prozess:**

**Stufe 1: Chunk-Vektorsuche**
- Führt Vektor-Ähnlichkeitssuche über Chunks durch (top-k)
- Ergebnisse werden mit `retrieval_method: "hybrid"` und `source_type: "chunk"` markiert

**Stufe 2: Graph-Expansion von Chunks**
- Für jeden abgerufenen Chunk werden verbundene Entitäten über `FROM_CHUNK`-Beziehungen gefunden
- Traversiert zu Nachbar-Entitäten über nicht-lexikalische Beziehungen
- Sammelt zusätzliche Chunks, die mit Nachbar-Entitäten verbunden sind
- Diese Stufe nutzt die Graphstruktur, um über die initialen Vektor-Ergebnisse hinaus zu expandieren

**Stufe 3: Unabhängige Entitäts-Vektorsuche**
- Führt separate Vektorsuche über `Entity`-Knoten durch
- Unabhängig von Chunk-Retrieval-Ergebnissen
- Bietet entitätszentrierte semantische Matches

**Stufe 4: Bildsuche (Optional)**
- Verwendet einen spezialisierten Bild-Retriever, um relevante Bilder zu finden
- Bilder werden in Textbeschreibungen konvertiert
- Mit `type: "image"` in Metadaten markiert

**Deduplizierung:**
Der Hybrid-Retriever implementiert Deduplizierungslogik, um zu vermeiden, dass dasselbe Dokument mehrfach zurückgegeben wird:
- Dokumente werden durch eine Kombination von: `(page_content, source_file, page, chunk_id)` identifiziert
- Nur eindeutige Dokumente werden zurückgegeben
- Ähnlichkeits-Scores werden von der ursprünglichen Retrieval-Stufe beibehalten

**Ergebnisaggregation:**
Alle abgerufenen Dokumente werden in eine einzige Liste kombiniert, mit Metadaten, die ihre Quelle angeben:
- `retrieval_method`: "hybrid"
- `source_type`: "chunk", "entity" oder "image"
- `score`: Original-Ähnlichkeits-Score (falls verfügbar)

#### 3.3.3 Vorteile und Limitierungen

**Vorteile:**
- Umfassende Abdeckung durch Kombination mehrerer Informationsquellen
- Nutzt sowohl semantische Ähnlichkeit als auch Graphstruktur
- Beinhaltet multimodale Informationen (Text und Bilder)
- Reduziert das Risiko, relevante Informationen zu verpassen

**Limitierungen:**
- Langsamste Retrieval-Methode (mehrere Stufen)
- Höhere Rechenkosten
- Kann redundante Informationen abrufen
- Komplexer zu optimieren und abzustimmen


## 4. Generierungsarchitektur

### 4.1 Multi-Method-Generierung

Die Generierungsstufe produziert drei unabhängige Antworten, eine für jede Retrieval-Methode. Dieses Design ermöglicht vergleichende Evaluierung von Retrieval-Strategien und bietet mehrere Antwortperspektiven.

#### 4.1.1 Generierungsprozess

**Sequenzielle Ausführung:**
Alle drei Generierungsaufgaben werden sequenziell (nicht parallel) ausgeführt, um sicherzustellen:
- Deterministische Ergebnisse
- Vollständige Beobachtbarkeit
- Genaue Zeitmessungen
- Ressourcenverwaltung

**Pro-Methode-Prompt-Konstruktion:**
Jede Retrieval-Methode erhält einen methodenspezifischen Prompt, der enthält:
- Abgerufenen Kontext (formatierte Dokumente)
- Benutzerfrage
- Zielsprachen-Spezifikation
- Methodenspezifische Anweisungen (falls zutreffend)

**Prompt-Vorlage:**
```
Antworte nur mit bereitgestelltem Kontext. Leite vernünftige Antworten aus Dokumenten und Historie ab. 
Antworte in 2-3 Sätzen. Spekuliere nicht.

Kontext:
{context}

Frage:
{question}

Du MUSST auf {language} antworten.
```

**LLM-Konfiguration:**
- **Modell**: `gemma3:4b` (optimiert für Geschwindigkeit und Effizienz)
- **Strukturierte Ausgabe**: Antworten werden als strukturierte `AnswerResult`-Objekte zurückgegeben
- **Timeout**: Effektiv unendlich (999999999 Sekunden), um Timeouts während der Evaluierung zu verhindern

#### 4.1.2 Antwortextraktion

Das System extrahiert Antworten aus strukturierten LLM-Antworten mit einem Coercion-Mechanismus, der mehrere Antwortformate handhabt:
- Pydantic-Modellinstanzen
- JSON-Strings
- Dictionary-Objekte
- Klartext (Fallback)

**Antwortspeicherung:**
Jede generierte Antwort wird im Zustand mit folgender Struktur gespeichert:
```python
generated_answers = {
    "vector": {
        "answer": "...",
        "prompt": "...",
        "documents": [...],
        "generation": AIMessage(...)
    },
    "graph": {...},
    "hybrid": {...}
}
```

#### 4.1.3 Kontextserialisierung

Für API-Streaming und Evaluierungszwecke werden Dokumente in JSON-kompatibles Format serialisiert. Der Serialisierungsprozess:
- Schließt Embedding-Vektoren aus (um Payload-Größe zu reduzieren)
- Erhält Metadaten (Quelldatei, Seitennummern, Chunk-IDs)
- Behält Dokumentstruktur bei

**Serialisierungsfunktion:**
```python
def _serialize_documents(docs: List[Document]) -> List[Dict[str, Any]]:
    EXCLUDE_FIELDS = {"embedding", "embeddings", "embedding_vector", "vector"}
    # Filtert große Binärdaten heraus, während wesentliche Metadaten erhalten bleiben
```

---

## 5. Evaluierungsarchitektur

### 5.1 Halluzinationserkennung

#### 5.1.1 Architektur

Die Halluzinationserkennung wird unabhängig für die Antwort jeder Retrieval-Methode durchgeführt. Das System verwendet satzweise semantische Ähnlichkeit, um zu bestimmen, ob jede Aussage in der generierten Antwort im abgerufenen Kontext verankert ist.

#### 5.1.2 Implementierung

**Satzaufteilung:**
Antworten werden mit spaCys deutschem Sprachmodell (`de_core_news_sm`) in Sätze aufgeteilt. Dies bietet linguistisch bewusste Satzgrenzen.

**Batch-Embedding-Optimierung:**
Um die Performance zu verbessern, verwendet das System Batch-Embedding:
1. Alle Aussagen aus einer Antwort werden in einem einzigen Batch-Aufruf eingebettet
2. Alle Sätze aus einem Dokument werden in einem einzigen Batch-Aufruf pro Dokument eingebettet
3. Dies reduziert die Anzahl der API-Aufrufe von O(n×m) auf O(n+m), wobei n die Anzahl der Aussagen und m die Anzahl der Dokumente ist

**Ähnlichkeitsberechnung:**
Für jede Aussage wird Cosinus-Ähnlichkeit gegen alle Sätze in allen abgerufenen Dokumenten berechnet:
- Aussage-Embedding: $\mathbf{s}$
- Satz-Embeddings: $\{\mathbf{s}_1, \mathbf{s}_2, ..., \mathbf{s}_n\}$
- Ähnlichkeit: $\text{cos}(\mathbf{s}, \mathbf{s}_i) = \frac{\mathbf{s} \cdot \mathbf{s}_i}{||\mathbf{s}|| \cdot ||\mathbf{s}_i||}$

**Verankerungsbestimmung:**
Eine Aussage gilt als "verankert", wenn:
- Die maximale Ähnlichkeit zu einem Satz den Schwellenwert überschreitet (Standard: 0.7)
- Der Ähnlichkeitsschwellenwert wird empirisch basierend auf Embedding-Modell-Charakteristika bestimmt

**Binärer Score:**
Der Gesamt-Halluzinations-Score ist binär:
- `"yes"`: Alle Aussagen sind verankert (keine Halluzinationen)
- `"no"`: Mindestens eine Aussage ist nicht verankert (Halluzination erkannt)

**Pro-Methode-Ergebnisse:**
Ergebnisse werden separat für jede Methode gespeichert:
```python
hallucination_details_by_method = {
    "vector": {
        "binary_score": "yes",
        "grounded_statements": 4,
        "total_statements": 4,
        "statement_details": [...]
    },
    "graph": {...},
    "hybrid": {...}
}
```

#### 5.1.3 Vorkomputierte Embeddings

Das System versucht, vorkomputierte Chunk-Embeddings aus Neo4j zu verwenden, um Neuberechnung zu vermeiden:
1. Chunk-IDs werden aus abgerufenen Dokumenten extrahiert
2. Embeddings werden aus Neo4j abgefragt: `MATCH (c:Chunk) WHERE c.id IN $ids RETURN c.embedding`
3. Wenn Embeddings nicht verfügbar sind, werden sie on-the-fly berechnet

Diese Optimierung reduziert die Berechnungszeit für große Dokumentsätze erheblich.

### 5.2 Antwortqualitätsbewertung

#### 5.2.1 Architektur

Die Antwortqualitätsbewertung evaluiert, ob die generierte Antwort alle Aspekte der Frage angemessen adressiert. Dies wird mit einem separaten LLM (Judge-Modell) durchgeführt, das sich auf Evaluierungsaufgaben spezialisiert.

#### 5.2.2 Implementierung

**Judge-Modell:**
- **Modell**: `gemma3:12b` (größeres Modell für bessere Evaluierungsqualität)
- **Timeout**: Effektiv unendlich (999999999 Sekunden)
- **Strukturierte Ausgabe**: Gibt `GradedAnswer`-Objekte mit binärem Score und Liste fehlender Aspekte zurück

**Bewertungs-Prompt:**
```
Finde fehlende Aspekte in der Antwort auf die Frage.
FRAGE:
{question}

ANTWORT:
{generation}

Du MUSST auf {language} antworten.
```

**Strukturierte Ausgabe:**
```python
class GradedAnswer(BaseModel):
    binary_score: Literal["yes", "no"]  # "yes" wenn vollständig, "no" wenn Aspekte fehlen
    missing_aspects: List[str]  # Liste der nicht adressierten Aspekte
```

**Pro-Methode-Bewertung:**
Die Antwort jeder Retrieval-Methode wird unabhängig bewertet:
```python
grade_by_method = {
    "vector": {
        "binary_score": "yes",
        "missing_aspects": []
    },
    "graph": {...},
    "hybrid": {...}
}
```

**Fallback-Mechanismus:**
Wenn die strukturierte Ausgabe-Dekodierung fehlschlägt, fällt das System auf eine Standard-Bewertung zurück:
- `binary_score: "yes"`
- `missing_aspects: []`

Dies stellt sicher, dass die Pipeline auch dann fortfährt, wenn das Judge-Modell fehlschlägt.

### 5.3 RAGAS-Evaluierung

#### 5.3.1 Architektur

RAGAS (Retrieval-Augmented Generation Assessment) ist ein Framework zur Evaluierung von RAG-Systemen. Das System verwendet **ausschließlich RAGAS-Metriken** für die Evaluierung, ohne heuristische Fallbacks. RAGAS-Metriken werden in der Hauptpipeline über den `compute_ragas`-Knoten berechnet, der nach allen anderen Evaluierungsschritten (check_hallucination, grade_answer) läuft.

#### 5.3.2 Metriken

Das System berechnet zwei RAGAS-Metriken:

1. **Faithfulness**: Misst, ob die Antwort im bereitgestellten Kontext verankert ist
   - Verwendet RAGAS Faithfulness-Metrik mit `gemma3:4b`-Modell
   - Evaluiert die Verankerung jeder Aussage im Kontext
   
2. **Answer Relevancy**: Misst, wie relevant die Antwort zur Frage ist
   - Verwendet RAGAS ResponseRelevancy-Metrik mit `gemma3:12b`-Modell
   - LLM-basierte Evaluierung der Antwortrelevanz

**Wichtig**: Alle heuristischen Methoden wurden entfernt. Das System verwendet nur RAGAS-Metriken. Wenn die RAGAS-Evaluierung fehlschlägt, werden leere Ergebnisse zurückgegeben (keine Fallback-Scores).

#### 5.3.3 Implementierung

**In-Pipeline-Evaluierung:**
Die RAGAS-Evaluierung wird in der Hauptpipeline über den `compute_ragas`-Knoten durchgeführt:
1. Läuft nach allen anderen Pipeline-Schritten (retrieve, generate, check_hallucination, grade_answer)
2. Berechnet Metriken für alle drei Retrieval-Methoden (vector, graph, hybrid)
3. Gibt Ergebnisse sofort mit jeder Anfrage zurück

**Konfiguration:**
```python
from ragas.run_config import RunConfig

run_config = RunConfig(
    timeout=300.0,  # 5 Minuten Timeout
    max_retries=3,
    max_wait=60,
    max_workers=1   # Sequenzielle Verarbeitung
)
```

**Ollama-Adapter:**
Benutzerdefinierte Adapter sind implementiert, um Ollama-Modelle mit RAGAS zu verwenden:
- `RagasOllamaLLM`: Wrappt Ollama-Client für RAGAS LLM-Interface
- `RagasLocalEmbeddings`: Wrappt Ollama-Embeddings für RAGAS Embedding-Interface

**Fehlerbehandlung:**
- Wenn die RAGAS-Evaluierung fehlschlägt, werden leere Ergebnisse zurückgegeben (keine heuristischen Fallbacks)
- System protokolliert Fehler für Monitoring und Debugging
- Telemetrie erfasst Fehler für Beobachtbarkeit

#### 5.3.4 Rationale für RAGAS-Only-Ansatz

Das System verwendet ausschließlich RAGAS-Metriken, weil:
1. **Konsistenz**: Standardisierte Evaluierung mit branchenüblichen Metriken
2. **Reproduzierbarkeit**: RAGAS-Metriken sind wohldefiniert und reproduzierbar
3. **Keine Heuristiken**: Eliminiert subjektive heuristische Berechnungen
4. **Umfassende Evaluierung**: RAGAS bietet umfassende Bewertung der Antwortqualität

---

## 6. Zustandsverwaltung und Workflow-Orchestrierung

### 6.1 LangGraph-Zustandsgraph

#### 6.1.1 Graphstruktur

Die Pipeline ist als Zustandsgraph mit LangGraph implementiert, wobei:
- **Knoten** Verarbeitungsschritte repräsentieren
- **Kanten** Zustandsübergänge repräsentieren
- **Bedingte Kanten** dynamisches Routing basierend auf Zustandswerten ermöglichen

**Knotendefinitionen:**
```python
workflow.add_node("retrieve", parallel_retrieve)
workflow.add_node("generate", generate)
workflow.add_node("check_hallucination", check_hallucination)
workflow.add_node("grade_answer", grade_answer)
workflow.add_node("compute_ragas", compute_ragas)
workflow.add_node("handle_missing_aspects", handle_missing_aspects)
workflow.add_node("handle_no_docs", handle_no_docs)
```

**Kantendefinitionen:**
- **Direkte Kanten**: Feste Übergänge (z.B. `generate → check_hallucination`)
- **Bedingte Kanten**: Dynamisches Routing basierend auf Routing-Entscheidungen

#### 6.1.2 Routing-Logik

**Retrieval-Routing:**
Nach dem Retrieval routet das System basierend auf Dokumentverfügbarkeit:
- `"docs_found"`: Dokumente abgerufen → fortfahren mit Generierung
- `"rephrase"`: Keine Dokumente, erster Versuch → Frage umformulieren
- `"no_knowledge"`: Keine Dokumente, bereits umformuliert → mit leerem Kontext generieren

**Bewertungs-Routing:**
Nach der Antwortbewertung routet das System basierend auf Qualität:
- `"no_missing"`: Antwort ist vollständig → Pipeline beenden
- `"missing_detected"`: Fehlende Aspekte gefunden → Prompt anreichern und regenerieren
- `"max retries"`: Maximale Wiederholungen überschritten → Pipeline beenden
- `"error"`: Fehler aufgetreten → Pipeline beenden

#### 6.1.3 Zustandsschema

Das `GraphState` TypedDict definiert das vollständige Zustandsschema:

**Eingabefelder:**
- `question`: Originale Benutzerfrage
- `rephrased_question`: Umformulierte Version (falls zutreffend)
- `language`: Zielsprache
- `chat_id`: Konversations-Identifikator
- `k`: Top-k-Parameter für Retrieval

**Retrieval-Felder:**
- `vector_documents`: Dokumente aus Vektor-Retrieval
- `graph_documents`: Dokumente aus Graph-Traversierung
- `hybrid_documents`: Dokumente aus Hybrid-Retrieval
- `documents`: Rückwärtskompatibilität (normalerweise hybrid)

**Generierungsfelder:**
- `generated_answers`: Dict mit Antworten für alle drei Methoden
- `method_prompts`: Dict mit Prompts für jede Methode
- `generation`: AIMessage mit JSON-Payload aller Antworten und Kontext

**Evaluierungsfelder:**
- `hallucination_details_by_method`: Pro-Methode-Halluzinationsergebnisse
- `grade_answer_by_method`: Pro-Methode-Bewertungsergebnisse
- `missing_aspects`: Liste fehlender Aspekte (Rückwärtskompatibilität)

**Kontrollflussfelder:**
- `routing_decision`: Aktuelle Routing-Entscheidung
- `loop_step`: Aktuelle Iterationsnummer
- `count`: Wiederholungszähler
- `max_retries`: Maximale erlaubte Wiederholungen

**Beobachtbarkeitsfelder:**
- `trace_id`: OpenTelemetry-Trace-ID
- `_req_start`: Request-Start-Zeitstempel

### 6.2 Sequenzielle Verarbeitungsgarantien

#### 6.2.1 API-Level-Sequenzielle Verarbeitung

Die API erzwingt sequenzielle Verarbeitung auf Request-Ebene mit einem `asyncio.Semaphore`:

```python
REQUEST_SEMAPHORE = asyncio.Semaphore(1)

async def stream_question(...):
    async with REQUEST_SEMAPHORE:
        # Nur eine Anfrage wird gleichzeitig verarbeitet
```

**Rationale:**
- Verhindert gleichzeitige Ausführung, die zu nicht-deterministischen Ergebnissen führen könnte
- Gewährleistet genaue Zeitmessungen
- Verhindert Ressourcenkonflikte
- Vereinfacht Debugging und Beobachtbarkeit

#### 6.2.2 Client-Level-Sequenzielle Verarbeitung

Das Evaluierungsskript erzwingt sequenzielle Verarbeitung auf HTTP-Client-Ebene:

```python
limits = httpx.Limits(
    max_connections=1,
    max_keepalive_connections=0
)
```

**Rationale:**
- Stellt sicher, dass HTTP-Anfragen sequenziell gesendet werden
- Verhindert, dass Connection-Pooling gleichzeitige Anfragen verursacht
- Funktioniert in Verbindung mit API-Semaphor für vollständige Sequentialität

#### 6.2.3 Pipeline-Level-Sequenzielle Verarbeitung

Innerhalb jeder Anfrage werden Pipeline-Stufen sequenziell ausgeführt:
1. Alle drei Retriever werden sequenziell ausgeführt (nicht parallel)
2. Alle drei Generatoren werden sequenziell ausgeführt
3. Alle drei Halluzinationsprüfungen werden sequenziell ausgeführt
4. Alle drei Bewertungsoperationen werden sequenziell ausgeführt

**Rationale:**
- Gewährleistet deterministische Ausführungsreihenfolge
- Ermöglicht genaue pro-Methode-Zeitmessung
- Verhindert Ressourcenkonflikte
- Vereinfacht Zustandsverwaltung

---

## 7. Beobachtbarkeit und Monitoring

### 7.1 OpenTelemetry-Integration

#### 7.1.1 Tracing-Architektur

Das System implementiert umfassendes verteiltes Tracing mit OpenTelemetry. Jede Pipeline-Stufe erstellt Spans, die erfassen:
- Operationsname
- Dauer
- Attribute (Frage, Methode, Dokumentanzahlen, etc.)
- Events (Top-Chunks, Fehler, etc.)
- Eltern-Kind-Beziehungen

**Span-Hierarchie:**
```
rag_request (Root-Span)
├── parallel_retrieve
│   ├── retrieve.vector
│   ├── retrieve.graph
│   └── retrieve.hybrid
├── generate
│   ├── generate.vector
│   ├── generate.graph
│   └── generate.hybrid
├── check_hallucination
│   ├── check_hallucination.vector
│   ├── check_hallucination.graph
│   └── check_hallucination.hybrid
├── grade_answer
│   ├── grade_answer.vector
│   ├── grade_answer.graph
│   └── grade_answer.hybrid
└── compute_ragas
    ├── compute_ragas.vector
    ├── compute_ragas.graph
    └── compute_ragas.hybrid
```

**Span-Attribute:**
Jeder Span enthält relevante Attribute:
- `rag.question`: Die Benutzerfrage
- `rag.retrieval_method`: Welche Methode (vector/graph/hybrid)
- `rag.retrieve.doc_count`: Anzahl abgerufener Dokumente
- `rag.answer`: Generierte Antwort (Vorschau)
- `rag.hallucination.binary`: Halluzinations-Binär-Score
- `rag.grade.binary`: Qualitätsbewertungs-Binär-Score
- `rag.ragas.{method}.faithfulness`: RAGAS Faithfulness-Score pro Methode
- `rag.ragas.{method}.answer_relevancy`: RAGAS Answer Relevancy-Score pro Methode

#### 7.1.2 Metriken-Sammlung

Das System sammelt Prometheus-Metriken für:
- **Request-Zähler**: Gesamtanfragen, Retrievals, Generierungen
- **Gauges**: Dokumentanzahlen, Kontextlängen, Fragenlängen
- **Histogramme**: Ähnlichkeits-Scores, Token-Verbrauch

**Metrik-Beispiele:**
- `rag_duration_seconds`: Gesamte Pipeline-Dauer
- `rag_input_tokens_total`: Gesamte verbrauchte Input-Tokens
- `rag_output_tokens_total`: Gesamte generierte Output-Tokens
- `rag_question_chunk_similarity`: Ähnlichkeit zwischen Frage und Chunks
- `rag_answer_chunk_similarity`: Ähnlichkeit zwischen Antwort und Chunks

#### 7.1.3 Trace-ID-Propagierung

Jede Anfrage erhält eine eindeutige Trace-ID, die:
- Am API-Einstiegspunkt generiert wird
- Im Pipeline-Zustand gespeichert wird
- Durch alle Pipeline-Stufen propagiert wird
- In allen Spans und Metriken enthalten ist
- An den Client für Korrelation zurückgegeben wird

### 7.2 Visualisierungsinfrastruktur

#### 7.2.1 Grafana-Dashboards

Grafana-Dashboards bieten Visualisierung von:
- **Pro-Methode-Retrieval**: Dokumentanzahlen, Frage, Methode für jeden Retrieval-Typ
- **Pro-Methode-Generierung**: Antworten, Antwortlängen, Token-Verbrauch
- **Pro-Methode-Halluzination**: Binäre Scores, verankerte/gesamte Aussagen
- **Pro-Methode-Bewertung**: Binäre Scores, fehlende Aspekte-Anzahlen
- **Trace-Flow**: Vollständige Trace-Visualisierung mit allen Spans
- **Frage-Antwort-Paare**: Verknüpft durch Trace-ID für Korrelation

**Dashboard-Features:**
- Klickbare Trace-IDs, die zu vollständigen Trace-Ansichten verlinken
- Farbcodierte binäre Scores (grün für "yes", rot für "no")
- Zeitreihen-Visualisierungen für Metriken
- Tabellenansichten für detaillierte Span-Informationen

#### 7.2.2 Prometheus-Metriken

Prometheus sammelt Zeitreihen-Metriken, die mit PromQL abgefragt werden können:
- Aggregation nach Trace-ID
- Zeitbereichsabfragen
- Statistische Analyse (Mittelwert, Median, Perzentile)

#### 7.2.3 Tempo-Verteiltes Tracing

Tempo speichert verteilte Traces, die ermöglichen:
- End-to-End-Request-Tracing
- Span-Korrelation über Services hinweg
- Performance-Engpass-Identifikation
- Fehler-Ursachenanalyse

---

## 8. Tool-Auswahl und Konfiguration

### 8.1 Kern-Framework: LangGraph

#### 8.1.1 Auswahl-Rationale

LangGraph wurde für Pipeline-Orchestrierung ausgewählt, weil:
1. **Zustandsbasierte Workflows**: Native Unterstützung für zustandsbasierte, mehrstufige Workflows
2. **LLM-Integration**: Speziell für LLM-basierte Anwendungen entwickelt
3. **Bedingtes Routing**: Eingebaute Unterstützung für dynamisches Routing basierend auf Zustand
4. **Beobachtbarkeit**: Integriert sich gut mit OpenTelemetry
5. **Python-Ökosystem**: Nahtlose Integration mit LangChain und Python-Tooling

#### 8.1.2 Konfiguration

**Zustandsgraph-Muster:**
- Verwendet `StateGraph` für Workflow-Definition
- `TypedDict` für typsicheres Zustandsschema
- Bedingte Kanten für dynamisches Routing

**Streaming-Modus:**
- `stream_mode="messages"`: Streamt Zwischenergebnisse
- Ermöglicht Echtzeit-Feedback an Clients
- Unterstützt inkrementelle Ergebnislieferung

### 8.2 Vektordatenbank: Neo4j

#### 8.2.1 Auswahl-Rationale

Neo4j wurde ausgewählt, weil:
1. **Native Vektor-Unterstützung**: Eingebaute Vektor-Index-Unterstützung (seit Version 5.11)
2. **Graph-Fähigkeiten**: Native Graph-Datenbank für Beziehungstraversierung
3. **Einheitliche Speicherung**: Einzelne Datenbank für sowohl Vektor- als auch Graph-Operationen
4. **LangChain-Integration**: Gut unterstützte LangChain-Integrationen
5. **ACID-Transaktionen**: Gewährleistet Datenkonsistenz

#### 8.2.2 Konfiguration

**Vektor-Indizes:**
- `retrieval`: Vektor-Index über `Chunk`-Knoten
- `entity_retrieval`: Vektor-Index über `Entity`-Knoten

**Index-Konfiguration:**
```cypher
CREATE VECTOR INDEX retrieval IF NOT EXISTS
FOR (c:Chunk) ON c.embedding
OPTIONS {
  indexConfig: {
    `vector.dimensions`: 1024,
    `vector.similarity_function`: 'cosine'
  }
}
```

**Graphstruktur:**
- Knoten: `Document`, `Chunk`, `Entity`
- Beziehungen: `HAS_CHUNK`, `FROM_CHUNK`, Entitätsbeziehungen

### 8.3 LLM-Service: Ollama

#### 8.3.1 Auswahl-Rationale

Ollama wurde ausgewählt, weil:
1. **Lokale Bereitstellung**: Kann lokal ohne externe API-Abhängigkeiten laufen
2. **Modell-Flexibilität**: Unterstützt mehrere Modelle (gemma3, bge-m3, etc.)
3. **Kosteneffizienz**: Keine pro-Token-API-Kosten
4. **Datenschutz**: Daten verlassen die lokale Infrastruktur nicht
5. **Anpassung**: Ermöglicht Modell-Fine-Tuning und Anpassung

#### 8.3.2 Modell-Konfiguration

**Generierungsmodell:**
- **Modell**: `gemma3:4b`
- **Anwendungsfall**: Antwortgenerierung
- **Rationale**: Ausgewogene Performance und Qualität

**Evaluierungsmodell:**
- **Modell**: `gemma3:12b`
- **Anwendungsfall**: Antwortbewertung, RAGAS-Evaluierung
- **Rationale**: Höhere Qualität für Evaluierungsaufgaben

**Embedding-Modell:**
- **Modell**: `bge-m3:latest`
- **Anwendungsfall**: Text-Embeddings
- **Rationale**: Mehrsprachige Unterstützung, hochwertige Embeddings

#### 8.3.3 Timeout-Konfiguration

**Unendliche Timeouts:**
Alle LLM-Clients sind mit effektiv unendlichen Timeouts (999999999 Sekunden) konfiguriert, um:
- Timeouts während lang laufender Evaluierungen zu verhindern
- Vollständige Datensammlung zu gewährleisten
- Deterministische Evaluierung zu unterstützen

**Implementierung:**
```python
_judge_llm = OllamaClient(
    model="gemma3:12b",
    base_url=OLLAMA_BASE_URL,
    timeout=999999999  # Effektiv unendlich
)
```

### 8.4 Embedding-Framework: LangChain OllamaEmbeddings

#### 8.4.1 Auswahl-Rationale

LangChains `OllamaEmbeddings`-Wrapper wurde ausgewählt, weil:
1. **Standardisiertes Interface**: Konsistente API über verschiedene Embedding-Provider hinweg
2. **Batch-Unterstützung**: Eingebaute Unterstützung für Batch-Embedding
3. **Async-Unterstützung**: Native async/await-Unterstützung
4. **Integration**: Nahtlose Integration mit LangChain-Vektor-Stores

#### 8.4.2 Konfiguration

**Modell-Konfiguration:**
```python
_embedding = OllamaEmbeddings(
    model="bge-m3:latest",
    base_url=OLLAMA_BASE_URL
)
```

**Batch-Verarbeitung:**
Der Wrapper unterstützt Batch-Embedding über die `embed_documents()`-Methode, die in der Halluzinationserkennung für Performance-Optimierung umfassend verwendet wird.

### 8.5 NLP-Framework: spaCy

#### 8.5.1 Auswahl-Rationale

spaCy wurde für Satzaufteilung ausgewählt, weil:
1. **Sprachspezifische Modelle**: Hochwertiges deutsches Sprachmodell (`de_core_news_sm`)
2. **Linguistisches Bewusstsein**: Versteht Satzgrenzen besser als einfache Regex
3. **Performance**: Schnelle Verarbeitung geeignet für Echtzeitanwendungen
4. **Zuverlässigkeit**: Gut getestet und weit verbreitet

#### 8.5.2 Konfiguration

**Modell:**
- `de_core_news_sm`: Deutsches Sprachmodell optimiert für Satzsegmentierung

**Verwendung:**
```python
nlp = spacy.load("de_core_news_sm")
doc = nlp(text)
sentences = [sent.text.strip() for sent in doc.sents]
```

### 8.6 Web-Framework: FastAPI

#### 8.6.1 Auswahl-Rationale

FastAPI wurde ausgewählt, weil:
1. **Async-Unterstützung**: Native async/await-Unterstützung für hohe Nebenläufigkeit
2. **Typsicherheit**: Eingebaute Typvalidierung mit Pydantic
3. **Dokumentation**: Automatische OpenAPI/Swagger-Dokumentation
4. **Performance**: Hohe Performance vergleichbar mit Node.js und Go
5. **Modernes Python**: Verwendet moderne Python-Features (Type Hints, async)

#### 8.6.2 Konfiguration

**Server-Konfiguration:**
- Port: 5000
- Async-Request-Verarbeitung
- SSE-Unterstützung für Streaming-Antworten

**Middleware:**
- CORS-Middleware für Cross-Origin-Anfragen
- Logging-Middleware für Request/Response-Logging

### 8.7 Beobachtbarkeits-Stack

#### 8.7.1 OpenTelemetry Collector

**Auswahl-Rationale:**
- Standardprotokoll (OTLP) für Telemetriedaten
- Unterstützt mehrere Exporter (Prometheus, Tempo)
- Batch-Verarbeitung für Effizienz
- Konfigurierbare Stichprobenentnahme

**Konfiguration:**
- Receiver: OTLP (HTTP, gRPC)
- Exporter: Prometheus, Tempo
- Prozessoren: Batch-Prozessor

#### 8.7.2 Prometheus

**Auswahl-Rationale:**
- Branchenstandard für Metriken-Sammlung
- Leistungsstarke Abfragesprache (PromQL)
- Langzeitspeicher-Fähigkeiten
- Reichhaltiges Ökosystem von Exporters und Integrationen

#### 8.7.3 Tempo

**Auswahl-Rationale:**
- Entwickelt für verteiltes Tracing
- Effiziente Speicherung und Abfrage
- Integration mit Grafana
- Unterstützt Trace-Korrelation

#### 8.7.4 Grafana

**Auswahl-Rationale:**
- Einheitliche Visualisierung für Metriken und Traces
- Reichhaltige Dashboard-Fähigkeiten
- Alerting-Unterstützung
- Weite Verbreitung in der Industrie


## 9. Implementierungsdetails

### 9.1 Dokumentserialisierung

#### 9.1.1 Serialisierungsstrategie

Dokumente werden für API-Streaming und Evaluierungsspeicherung in JSON-kompatibles Format serialisiert. Der Serialisierungsprozess:

1. **Feldausschluss**: Entfernt große Binärdaten:
   - `embedding`, `embeddings`, `embedding_vector`, `vector`
   - `orig_elements` (große Binärdaten)

2. **Metadaten-Filterung**: Erhält wesentliche Metadaten:
   - Quelldateinamen
   - Seitennummern
   - Chunk-IDs
   - Ähnlichkeits-Scores
   - Retrieval-Methoden-Identifikatoren

3. **Inhaltserhaltung**: Behält bei:
   - `page_content`: Vollständiger Textinhalt
   - Wesentliche Metadaten für Evaluierung

#### 9.1.2 Rationale

Serialisierungsoptimierung ist notwendig, weil:
- Embedding-Vektoren groß sind (1024 Dimensionen × 4 Bytes = 4KB pro Vektor)
- Mehrere Dokumente pro Methode × 3 Methoden = erhebliche Payload-Größe
- Netzwerkbandbreiten-Limitierungen
- Speichereffizienz in CSV/Parquet-Dateien

### 9.2 Batch-Verarbeitungsoptimierungen

#### 9.2.1 Embedding-Batching

**Aussage-Embedding:**
- Alle Aussagen aus einer Antwort werden in einem einzigen Batch-Aufruf eingebettet
- Reduziert API-Aufrufe von O(n) auf O(1), wobei n die Anzahl der Aussagen ist

**Satz-Embedding:**
- Alle Sätze aus einem Dokument werden in einem einzigen Batch-Aufruf pro Dokument eingebettet
- Reduziert API-Aufrufe von O(m) auf O(1) pro Dokument, wobei m die Anzahl der Sätze ist

**Performance-Auswirkung:**
- Typische Verbesserung: 5-10x schnellere Halluzinationserkennung
- Reduziert Ollama-API-Last
- Verbessert Gesamtsystemdurchsatz

#### 9.2.2 Vorkomputierte Embeddings

**Strategie:**
1. Extrahiert Chunk-IDs aus abgerufenen Dokumenten
2. Fragt Embeddings aus Neo4j in Batch ab
3. Verwendet vorkomputierte Embeddings, falls verfügbar
4. Fällt auf on-the-fly-Berechnung zurück, falls nicht verfügbar

**Performance-Auswirkung:**
- Eliminiert redundante Embedding-Berechnung
- Erhebliche Zeiteinsparungen für große Dokumentsätze
- Reduziert Ollama-API-Last

### 9.3 Zustandsmutationsmuster

#### 9.3.1 Immutable-Zustands-Updates

Während LangGraph-Zustand technisch mutierbar ist, folgt das System Mustern, die Nebenwirkungen minimieren:

1. **Explizite Returns**: Jeder Knoten gibt explizit aktualisierten Zustand zurück
2. **Zustandsmerging**: Verwendet Dictionary-Unpacking (`**state`), um Updates zu mergen
3. **Methodenspezifische Speicherung**: Speichert pro-Methode-Daten in separaten Schlüsseln

#### 9.3.2 Zustandsinitialisierung

Initialer Zustand wird mit Standardwerten erstellt:
```python
INITIAL_STATE = {
    "max_retries": 2,
    "count": 0,
    "loop_step": 0,
    "answers": 0,
    "k": 5
}
```

Jede Anfrage startet mit einer Kopie dieses initialen Zustands, um konsistente Startbedingungen zu gewährleisten.

### 9.4 Fehlerwiederherstellungsmechanismen

#### 9.4.1 Retriever-Fehlerbehandlung

Jeder Retriever hat individuelle Fehlerbehandlung:
```python
try:
    vector_docs = await vector_retriever.retrieve(question, top_k=k)
except Exception as e:
    log.error(f"Vector retrieval failed: {e}")
    vector_docs = []  # Fortfahren mit leerer Liste
```

**Rationale:**
- Verhindert, dass ein Retriever-Fehler andere blockiert
- Ermöglicht partielle Ergebnisse
- Ermöglicht graceful degradation

#### 9.4.2 Generierungs-Fehlerbehandlung

Jede Generierungsmethode hat individuelle Fehlerbehandlung:
```python
try:
    vector_result = await _generate_for_method("vector", ...)
except Exception as e:
    log.error(f"Vector generation failed: {e}")
    vector_result = {"answer": "", "prompt": "", ...}  # Standard leeres Ergebnis
```

**Rationale:**
- Verhindert, dass ein Methoden-Fehler andere blockiert
- Ermöglicht vergleichende Evaluierung auch bei partiellen Fehlern
- Behält Datenstrukturkonsistenz bei

#### 9.4.3 Strukturierte Ausgabe-Fallback

Wenn strukturierte Ausgabe-Dekodierung fehlschlägt:
```python
try:
    graded = await _llm.generate_structured_output(...)
except Exception:
    graded = GradedAnswer(binary_score="yes", missing_aspects=[])
```

**Rationale:**
- Verhindert Pipeline-Fehler aufgrund von LLM-Ausgabeformat-Problemen
- Ermöglicht Pipeline-Fortsetzung mit Standardwerten
- Behält Datenstrukturkonsistenz bei

---

## 10. Bereitstellung und Infrastruktur

### 10.1 Containerisierung

#### 10.1.1 Docker Compose-Architektur

Das System wird mit Docker Compose bereitgestellt, das mehrere Services orchestriert:

**Services:**
- **app**: Haupt-FastAPI-Anwendung
- **neo4j**: Graph-Datenbank mit Vektor-Unterstützung
- **ollama**: LLM-Service
- **otel-collector**: OpenTelemetry-Datensammlung
- **prometheus**: Metriken-Speicherung
- **tempo**: Verteiltes Tracing-Speicherung
- **grafana**: Visualisierung und Dashboards

#### 10.1.2 Service-Abhängigkeiten

Services sind mit Health-Checks und Abhängigkeiten konfiguriert:
- App wartet darauf, dass Neo4j und Ollama gesund sind
- Health-Checks stellen sicher, dass Services bereit sind, bevor abhängige Services starten
- Neustart-Richtlinien gewährleisten Service-Verfügbarkeit

### 10.2 Konfigurationsverwaltung

#### 10.2.1 Umgebungsvariablen

Konfiguration wird über Umgebungsvariablen verwaltet:
- `NEO4J_URI`: Neo4j-Verbindungsstring
- `NEO4J_USERNAME`, `NEO4J_PASSWORD`: Datenbank-Anmeldedaten
- `OLLAMA_BASE_URL`: Ollama-Service-URL
- `OTEL_CONNECTOR_HOST`, `OTEL_CONNECTOR_PORT`: OpenTelemetry-Collector-Standort

#### 10.2.2 Initialisierungssequenz

Das System folgt einer strikten Initialisierungssequenz:
1. Prüft Ollama-Gesundheit und Modell-Verfügbarkeit
2. Initialisiert Neo4j-Verbindungen
3. Erstellt Vektor-Indizes (falls nicht vorhanden)
4. Initialisiert LLM-Clients
5. Initialisiert Embedding-Modelle
6. Setup OpenTelemetry-Tracing

### 10.3 Ressourcenverwaltung

#### 10.3.1 Speicher-Konfiguration

**Neo4j:**
- Heap-Initialgröße: 512MB
- Heap-Max-Größe: 1GB
- Konfiguriert für Vektor-Index-Operationen

**Ollama:**
- Modell-Laden wird vom Ollama-Service verwaltet
- GPU-Beschleunigung, falls verfügbar

#### 10.3.2 Verbindungspooling

**Neo4j:**
- Verbindungspooling wird vom Neo4j-Treiber gehandhabt
- Automatische Wiederverbindung bei Fehler

**HTTP-Clients:**
- `httpx.AsyncClient` mit Verbindungslimits
- Sequenzielle Verarbeitung wird über Verbindungslimits erzwungen

---

## 11. Performance-Charakteristika

### 11.1 Zeitanalyse

#### 11.1.1 Retrieval-Performance

**Vektor-Retrieval:**
- Typische Dauer: 2-5 Sekunden
- Faktoren: Query-Embedding-Zeit, Vektorsuch-Zeit
- Optimierung: Vorkomputierte Embeddings reduzieren Zeit

**Graph-Traversierung:**
- Typische Dauer: 5-10 Sekunden
- Faktoren: Entitätssuche, Graph-Traversierung, Cypher-Query-Ausführung
- Optimierung: Indizierte Beziehungen verbessern Performance

**Hybrid-Retrieval:**
- Typische Dauer: 10-20 Sekunden
- Faktoren: Mehrere Stufen, Graph-Traversierung, Entitätssuche
- Optimierung: Parallele Ausführung unabhängiger Stufen (zukünftige Arbeit)

#### 11.1.2 Generierungs-Performance

**Pro-Methode-Generierung:**
- Typische Dauer: 5-15 Sekunden pro Methode
- Faktoren: Modellgröße, Antwortlänge, Kontextgröße
- Gesamt: 15-45 Sekunden für alle drei Methoden (sequenziell)

#### 11.1.3 Evaluierungs-Performance

**Halluzinationserkennung:**
- Typische Dauer: 10-30 Sekunden pro Methode
- Faktoren: Anzahl der Aussagen, Anzahl der Dokumente, Batch-Embedding-Effizienz
- Optimierung: Batch-Embedding reduziert Zeit erheblich

**Antwortbewertung:**
- Typische Dauer: 5-15 Sekunden pro Methode
- Faktoren: Modellgröße (12b), Antwortlänge
- Gesamt: 15-45 Sekunden für alle drei Methoden (sequenziell)

### 11.2 Skalierbarkeitsüberlegungen

#### 11.2.1 Sequenzielle Verarbeitungs-Trade-offs

**Vorteile:**
- Deterministische Ergebnisse
- Genaue Zeitmessungen
- Vereinfachtes Debugging
- Ressourcenverwaltung

**Nachteile:**
- Niedrigerer Durchsatz
- Längere Gesamtverarbeitungszeit
- Unterauslastung von Ressourcen

#### 11.2.2 Optimierungsmöglichkeiten

**Zukünftige Verbesserungen:**
1. **Paralleles Retrieval**: Führt drei Retriever parallel aus (beibehaltend sequenzielle pro-Anfrage)
2. **Parallele Generierung**: Führt drei Generatoren parallel aus
3. **Parallele Evaluierung**: Führt drei Evaluierungsaufgaben parallel aus
4. **Caching**: Cached Embeddings und Ähnlichkeits-Scores
5. **Batch-Verarbeitung**: Verarbeitet mehrere Fragen in Batches

---

## 12. Fazit

Dieses Dokument hat einen umfassenden architektonischen Überblick über ein Multi-Method-RAG-System präsentiert, das für Frage-Antwort-Anwendungen entwickelt wurde. Die Systemarchitektur demonstriert mehrere wichtige Innovationen:

1. **Multi-Method-Retrieval**: Integration von drei komplementären Retrieval-Strategien (vector, graph, hybrid) bietet umfassende Informationsabdeckung bei gleichzeitiger Beibehaltung methodenspezifischer Evaluierungsfähigkeiten.

2. **Sequenzielle Verarbeitungsgarantien**: Multi-Level-Sequenzielle Verarbeitungs-Erzwingung (API, Client, Pipeline) gewährleistet deterministische und reproduzierbare Evaluierungsergebnisse, kritisch für Forschungsanwendungen.

3. **Pro-Methode-Evaluierung**: Unabhängige Evaluierung der Antwort jeder Retrieval-Methode ermöglicht vergleichende Analyse und methodenspezifische Optimierung.

4. **Umfassende Beobachtbarkeit**: Vollständige OpenTelemetry-Integration mit pro-Methode-Tracing-Spans bietet detaillierte Einblicke in Systemverhalten und Performance.

5. **RAGAS-Only-Evaluierung**: Ausschließliche Verwendung von RAGAS-Metriken gewährleistet standardisierte und reproduzierbare Evaluierung ohne heuristische Fallbacks.

6. **Robuste Fehlerbehandlung**: Umfassende Fehlerbehandlung und Fallback-Mechanismen gewährleisten Systemzuverlässigkeit und Datensammlungsvollständigkeit.

Die Systemarchitektur balanciert Performance, Genauigkeit und Beobachtbarkeit, während die Flexibilität zur Erweiterung und Optimierung einzelner Komponenten beibehalten wird. Die Verwendung moderner Tools und Frameworks (LangGraph, Neo4j, Ollama, OpenTelemetry) bietet eine solide Grundlage für sowohl Forschung als auch Produktionsbereitstellung.

### 12.1 Zukünftige Arbeit

Potenzielle Bereiche für zukünftige Verbesserungen umfassen:
- Parallele Ausführung unabhängiger Operationen bei Beibehaltung sequenzieller Garantien
- Erweiterte Caching-Strategien für Embeddings und Ähnlichkeits-Scores
- Fine-Tuning von Retrieval-Methoden basierend auf Evaluierungsergebnissen
- Integration zusätzlicher Evaluierungsmetriken
- Performance-Optimierung durch Batch-Verarbeitung und Ressourcen-Pooling

---

## Referenzen

### Tools und Frameworks

- **LangGraph**: Zustandsbasierte Workflow-Orchestrierung für LLM-Anwendungen
- **LangChain**: Framework für die Entwicklung von LLM-gestützten Anwendungen
- **Neo4j**: Graph-Datenbank mit nativer Vektor-Unterstützung
- **Ollama**: Lokaler LLM-Service und Modellverwaltung
- **FastAPI**: Modernes Python-Web-Framework
- **OpenTelemetry**: Beobachtbarkeits-Framework
- **Prometheus**: Metriken-Sammlung und -Speicherung
- **Tempo**: Verteiltes Tracing-Backend
- **Grafana**: Metriken- und Trace-Visualisierung
- **spaCy**: Natural Language Processing-Bibliothek
- **RAGAS**: Retrieval-Augmented Generation Assessment-Framework

### Standards und Protokolle

- **OTLP**: OpenTelemetry-Protokoll
- **SSE**: Server-Sent Events
- **HTTP/1.1**: Hypertext Transfer Protocol
- **Cypher**: Neo4j-Abfragesprache


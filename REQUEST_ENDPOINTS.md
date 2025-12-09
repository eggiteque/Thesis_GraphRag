# Request-Endpunkte-Zusammenfassung

## Ollama-Server-Konfiguration

**Basis-URL:** `http://ollama:11434` (Container-zu-Container-Kommunikation)

Dies ist konfiguriert in:
- `config/init_things.py`: `OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://ollama:11434")`
- `docker-compose.yaml`: Umgebungsvariable `OLLAMA_BASE_URL: http://ollama:11434`
- Kann mit Umgebungsvariable überschrieben werden: `OLLAMA_BASE_URL`

## Verwendete API-Endpunkte

### 1. Health Check
- **Endpunkt:** `GET http://ollama:11434/api/version`
- **Verwendet in:** `config/init_things.py` → `check_ollama_health()`
- **Zweck:** Überprüfen, ob Ollama-Server läuft

### 2. Modelle auflisten
- **Endpunkt:** `GET http://ollama:11434/api/tags`
- **Verwendet in:** `config/init_things.py` → `ensure_models_available()`
- **Zweck:** Prüfen, ob erforderliche Modelle verfügbar sind

### 3. Modell pullen (falls fehlend)
- **Endpunkt:** `POST http://ollama:11434/api/pull`
- **Verwendet in:** `config/init_things.py` → `ensure_models_available()`
- **Zweck:** Fehlende Modelle herunterladen

### 4. Text generieren (LLM)
- **Endpunkt:** `POST http://ollama:11434/api/generate`
- **Verwendet in:** `services/llm_api.py` → `OllamaClient.generate()`
- **Zweck:** Text-Completions von LLM-Modellen generieren
- **Verwendete Modelle:**
  - `gemma3:4b` - Haupt-LLM für Antwortgenerierung
  - `gemma3:12b` - Judge-LLM für Evaluation und Bewertung
- **Request-Body:**
  ```json
  {
    "model": "gemma3:12b",
    "prompt": "...",
    "stream": false,
    "keep_alive": -1
  }
  ```

### 5. Embeddings
- **Endpunkt:** `POST http://ollama:11434/api/embed`
- **Verwendet in:** `langchain_ollama.OllamaEmbeddings` (via LangChain)
- **Modell:** `bge-m3:latest`
- **Zweck:** Embeddings für Text generieren

## Request-Fluss für RAGAS-Evaluation

1. **RAGAS ruft LLM-Adapter auf** → `RagasOllamaLLM.generate_text()`
2. **LLM-Adapter ruft auf** → `OllamaClient.generate()`
3. **HTTP POST an** → `http://ollama:11434/api/generate`
4. **Mit Modell** → `gemma3:12b`
5. **Antwort** → Generierter Text für Evaluation

## Netzwerk-Konfiguration

- **Container-Name:** `ollama` (Docker Compose Service-Name)
- **Port:** `11434` (Standard-Ollama-Port)
- **Protokoll:** HTTP (nicht HTTPS)
- **Verwendung:** Container-zu-Container-Kommunikation innerhalb des Docker-Netzwerks

## Fehlerbehebung

Wenn Requests hängen bleiben, prüfen:

1. **Können Sie den Server erreichen?** (vom Host-System)
   ```bash
   curl http://localhost:11434/api/version
   ```

2. **Antwortet der Server?** (vom Host-System)
   ```bash
   curl http://localhost:11434/api/tags
   ```

3. **Ist das Modell verfügbar?** (vom Host-System)
   ```bash
   curl http://localhost:11434/api/tags | grep gemma3:12b
   ```

4. **Einfache Generierung testen:** (vom Host-System)
   ```bash
   curl -X POST http://localhost:11434/api/generate \
     -H "Content-Type: application/json" \
     -d '{"model": "gemma3:12b", "prompt": "Hello", "stream": false}'
   ```

**Hinweis:** Innerhalb des Docker-Containers verwenden Sie `http://ollama:11434`, vom Host-System `http://localhost:11434`.

## Umgebungsvariable-Überschreibung

Sie können die Basis-URL überschreiben:
```bash
export OLLAMA_BASE_URL="http://localhost:11434"
```

Oder in Python:
```python
import os
os.environ["OLLAMA_BASE_URL"] = "http://localhost:11434"
```

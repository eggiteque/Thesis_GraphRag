# RAGAS-Metriken-Verifizierungsbericht

## Übersicht

Das System verwendet ausschließlich RAGAS-Metriken für die Evaluation von Antwortqualität. Alle heuristischen Methoden wurden entfernt, um eine konsistente und standardisierte Evaluation zu gewährleisten.

## Verwendete RAGAS-Metriken

### 1. Faithfulness

**Metrik**: RAGAS Faithfulness
**Modell**: `gemma3:4b`
**Beschreibung**: Prüft, ob die generierte Antwort im abgerufenen Kontext verankert ist. Bewertet die Verankerung jeder Aussage im Kontext.

**Implementierung**:
- Verwendet RAGAS `Faithfulness`-Metrik
- Läuft über den `compute_ragas`-Knoten in der Pipeline
- Wird für alle drei Retrieval-Methoden (vector, graph, hybrid) berechnet

### 2. Answer Relevancy

**Metrik**: RAGAS ResponseRelevancy
**Modell**: `gemma3:12b`
**Beschreibung**: Bewertet, wie relevant die generierte Antwort zur ursprünglichen Frage ist. LLM-basierte Bewertung der Relevanz.

**Implementierung**:
- Verwendet RAGAS `ResponseRelevancy`-Metrik
- Läuft über den `compute_ragas`-Knoten in der Pipeline
- Wird für alle drei Retrieval-Methoden (vector, graph, hybrid) berechnet

## Metriken-Extraktion

**Aktuelle Implementierung**:
```python
# Faithfulness-Extraktion
for key in ["faithfulness", "Faithfulness", "faithfulness_score"]:
    v = row.get(key)
    if _is_finite_number(v):
        faithfulness_value = float(v)
        break

# Answer Relevancy-Extraktion
for key in ["answer_relevancy", "response_relevancy", "answer_relevance", "ResponseRelevancy"]:
    v = row.get(key)
    if _is_finite_number(v):
        relevancy_value = float(v)
        break
```

**Status**: **KORREKT** - Unterstützt mehrere Namensvariationen für Robustheit

## SingleTurnSample Feldnamen

**Aktuelle Implementierung**:
```python
sample = SingleTurnSample(
    user_input=question or "",
    response=answer or "",
    retrieved_contexts=contexts or [],
    reference=None,
)
```

**Verifizierung**:  **KORREKT** - Alle Feldnamen sind korrekt:
- `user_input` 
- `response` 
- `retrieved_contexts` 
- `reference`  (optional, auf None gesetzt)

## Fehlerbehandlung

**Bei RAGAS-Fehlern**:
- System loggt den Fehler
- Gibt leere Ergebnisse zurück (keine Fallback-Scores)
- Telemetrie erfasst den Fehler für Monitoring

**Bei fehlenden Kontexten**:
- Answer Relevancy kann nicht berechnet werden
- System loggt Warnung
- Gibt `None` zurück statt Fallback-Score

## Konfiguration

**Umgebungsvariablen**:
- `ANSWER_RELEVANCY_LLM_MODEL`: Standard `gemma3:12b` (für Answer Relevancy)
- `OLLAMA_BASE_URL`: Ollama-Server-URL


## Zusammenfassung

1. SingleTurnSample Feldnamen - KORREKT
2. Metriken-Ausgabe-Name - Unterstützt mehrere Namensvariationen
3. Metriken-Auswahl - Nur RAGAS-Metriken (Faithfulness, Answer Relevancy)
5. Konsistente Evaluation - Nur RAGAS wird verwendet

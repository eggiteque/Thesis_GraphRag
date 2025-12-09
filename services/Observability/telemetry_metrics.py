"""
OpenTelemetry-Metriken-Konfiguration für das GraphRAG-System.

Dieses Modul stellt Funktionen für die Initialisierung von OpenTelemetry-Metriken
und verschiedene Metriken-Wrapper-Klassen bereit.
"""
import os
import logging
from typing import Dict, Optional, Tuple, Any
from threading import Lock

try:
    import opentelemetry
except ImportError:
    import subprocess, sys
    subprocess.check_call([
        sys.executable, "-m", "pip", "install",
        "opentelemetry-api==1.27.0",
        "opentelemetry-sdk==1.27.0",
        "opentelemetry-exporter-otlp==1.27.0"
    ])
    import opentelemetry
    
from opentelemetry.metrics import (
    set_meter_provider, get_meter, Observation,
)
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
from opentelemetry.sdk.resources import Resource

logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger("metrics")

_METRICS_SINGLETON: Optional[Dict[str, object]] = None
_PROVIDER: Optional[MeterProvider] = None


def _getenv_or_raise(key: str) -> str:
    """
    Gibt eine Umgebungsvariable zurück oder wirft einen RuntimeError, falls fehlend.

    Args:
        key: Name der Umgebungsvariable.

    Returns:
        Der Wert der Umgebungsvariable.

    Raises:
        RuntimeError: Wenn die Umgebungsvariable nicht gesetzt oder leer ist.
    """
    val = os.getenv(key)
    if not val:
        raise RuntimeError(f"Missing env var: {key}")
    return val


class LoggedCounter:
    """
    Counter-Wrapper, der jede Addition protokolliert, bevor er an OTel delegiert.

    Attributes:
        metric: Das zugrundeliegende OpenTelemetry-Counter-Instrument.
        name: Metriken-Name für Log-Nachrichten.
    """

    def __init__(self, metric, name: str):
        """
        Initialisiert den protokollierten Counter.

        Args:
            metric: Das OpenTelemetry-Counter-Instrument.
            name: Der Metriken-Name für Logging.
        """
        self.metric = metric
        self.name = name

    def add(self, value, attributes=None):
        """
        Fügt einen Wert zum Counter hinzu und protokolliert die Operation.

        Args:
            value: Der hinzuzufügende Betrag.
            attributes: Optionale Metriken-Attribute.

        Returns:
            Das Ergebnis von `self.metric.add(...)` (OTel SDK abhängig).
        """
        logging.debug(f"[Metric ADD] {self.name} += {value}, attrs={attributes}")
        return self.metric.add(value, attributes=attributes)


class _LatestValueStore:
    """
    Thread-sicherer Speicher für neueste Werte von beobachtbaren Gauges.

    Speichert `(value, attributes)` pro Gauge-Name, damit Callbacks die neueste
    Beobachtung verfügbar machen können, ohne Werte direkt an das Instrument zu pushen.
    """

    def __init__(self):
        """Erstellt einen leeren Wertespeicher."""
        self._lock = Lock()
        self._values: Dict[str, Tuple[Optional[float], Optional[Dict[str, Any]]]] = {}

    def set(self, name: str, value: float, attributes: Optional[Dict[str, Any]] = None):
        """
        Setzt den neuesten Wert und Attribute für einen Gauge.

        Args:
            name: Gauge-Metriken-Name.
            value: Numerischer Wert zum Aufzeichnen.
            attributes: Optionale Attribute, die dem Wert zugeordnet sind.
        """
        with self._lock:
            self._values[name] = (float(value), dict(attributes or {}))

    def get(self, name: str) -> Tuple[Optional[float], Dict[str, Any]]:
        """
        Ruft das neueste `(value, attributes)` für einen Gauge ab.

        Args:
            name: Gauge-Metriken-Name.

        Returns:
            Ein Tuple `(value, attributes)`. Wenn kein Wert vorhanden ist, ist `value`
            `None` und `attributes` ein leeres Dictionary.
        """
        with self._lock:
            v, a = self._values.get(name, (None, {}))
            return v, (a or {})


class GaugeFacade:
    """
    Facade, die eine Push-ähnliche API für beobachtbare Gauges bereitstellt.

    Methods:
        set(value, attributes): Setzt den neuesten Wert.
        record(value, attributes): Alias für `set(...)` für Drop-in-Verwendung.
    """

    def __init__(self, store: _LatestValueStore, name: str):
        """
        Initialisiert die Facade für einen benannten Gauge.

        Args:
            store: Backing-Store für neueste Werte.
            name: Gauge-Metriken-Name.
        """
        self._store = store
        self._name = name

    def set(self, value: float, attributes: Optional[Dict[str, Any]] = None):
        """
        Setzt den neuesten Wert (verwendet vom beobachtbaren Callback).

        Args:
            value: Numerischer Wert zum Aufzeichnen.
            attributes: Optionale Attribute.
        """
        logging.debug(f"[Gauge SET] {self._name} = {value}, attrs={attributes}")
        self._store.set(self._name, value, attributes)

    def record(self, value: float, attributes: Optional[Dict[str, Any]] = None):
        """Alias für `set(...)`, um bestehende Codepfade zu unterstützen.

        Args:
            value: Numeric value to record.
            attributes: Optional attributes.
        """
        self.set(value, attributes)


def _register_observable_gauge(meter, store: _LatestValueStore, name: str, description: str = "") -> GaugeFacade:
    """Create an observable gauge on the given meter and wire it to the store.

    The created gauge will report the latest value stored under `name`. If no
    value is present, the callback returns an empty list (no observation).

    Args:
        meter: OpenTelemetry meter to create the gauge on.
        store: Backing store that holds the latest values.
        name: Metric name for the gauge.
        description: Optional metric description.

    Returns:
        A `GaugeFacade` that allows setting/recording the latest value.
    """
    def _cb(_options):
        v, attrs = store.get(name)
        if v is None:
            return []
        return [Observation(v, attrs)]
    meter.create_observable_gauge(
        name=name,
        description=description or f"Latest value for {name}",
        callbacks=[_cb],
    )
    return GaugeFacade(store, name)


def get_metrics() -> Dict[str, object]:
    """Initialize the metrics provider and return metric instruments.

    Sets up an OTLP HTTP exporter using `OTEL_CONNECTOR_HOST` and
    `OTEL_CONNECTOR_PORT`, registers a `MeterProvider`, and creates counters and
    observable gauges used by the QA system.

    Returns:
        A dictionary mapping metric names to instruments:
            - Counters: `LoggedCounter` with `.add(...)`
            - Gauges: `GaugeFacade` with `.set(...)` and `.record(...)`

    Raises:
        RuntimeError: If required environment variables are missing.
    """
    global _METRICS_SINGLETON, _PROVIDER
    if _METRICS_SINGLETON is not None:
        return _METRICS_SINGLETON

    host = _getenv_or_raise("OTEL_CONNECTOR_HOST")
    port = _getenv_or_raise("OTEL_CONNECTOR_PORT")
    endpoint = f"http://{host}:{port}/v1/metrics"

    reader = PeriodicExportingMetricReader(OTLPMetricExporter(endpoint=endpoint))
    provider = MeterProvider(
        resource=Resource.create({"service.name": "qa-api"}),
        metric_readers=[reader],
    )
    set_meter_provider(provider)
    _PROVIDER = provider

    meter = get_meter("qa-api")

    rag_input_tokens_total  = LoggedCounter(meter.create_counter("rag_input_tokens_total"),  "rag_input_tokens_total")
    rag_output_tokens_total = LoggedCounter(meter.create_counter("rag_output_tokens_total"), "rag_output_tokens_total")
    rag_total_tokens_total  = LoggedCounter(meter.create_counter("rag_total_tokens_total"),  "rag_total_tokens_total")
    rag_retrieve_total      = LoggedCounter(meter.create_counter("retrieve_total"),          "retrieve_total")

    store = _LatestValueStore()

    rag_input_tokens        = _register_observable_gauge(meter, store, "rag_input_tokens",        "Latest input tokens (per run)")
    rag_output_tokens       = _register_observable_gauge(meter, store, "rag_output_tokens",       "Latest output tokens (per run)")
    rag_total_tokens        = _register_observable_gauge(meter, store, "rag_total_tokens",        "Latest total tokens (per run)")
    rag_duration_seconds    = _register_observable_gauge(meter, store, "rag_duration_seconds",    "End-to-end RAG duration (seconds)")

    rag_score_relevance     = _register_observable_gauge(meter, store, "rag_score_relevance",     "Latest RAGAS relevance score")
    rag_score_faithfulness  = _register_observable_gauge(meter, store, "rag_score_faithfulness",  "Latest RAGAS faithfulness score")

    rag_question_length         = _register_observable_gauge(meter, store, "rag_question_length",          "Question length (chars) per run")
    rag_retrieved_context_length= _register_observable_gauge(meter, store, "rag_retrieved_context_length", "Retrieved context length (chars) per run")
    rag_question_chunk_similarity = _register_observable_gauge(meter, store, "rag_question_chunk_similarity", "Latest question chunk similarity")
    rag_answer_chunk_similarity   = _register_observable_gauge(meter, store, "rag_answer_chunk_similarity",   "Latest answer chunk similarity")

    retrieve_docs_gauge = _register_observable_gauge(meter, store, "retrieve_docs_gauge", "Retrieved docs count (per run)")

    _METRICS_SINGLETON = {
        "rag_input_tokens_total":  rag_input_tokens_total,
        "rag_output_tokens_total": rag_output_tokens_total,
        "rag_total_tokens_total":  rag_total_tokens_total,
        "retrieve_total":          rag_retrieve_total,

        "rag_input_tokens":            rag_input_tokens,
        "rag_output_tokens":           rag_output_tokens,
        "rag_total_tokens":            rag_total_tokens,
        "rag_duration_seconds":        rag_duration_seconds,

        "rag_score_relevance":         rag_score_relevance,
        "rag_score_faithfulness":      rag_score_faithfulness,

        "rag_question_length":             rag_question_length,
        "rag_retrieved_context_length":    rag_retrieved_context_length,
        "rag_question_chunk_similarity":   rag_question_chunk_similarity,
        "rag_answer_chunk_similarity":     rag_answer_chunk_similarity,

        "retrieve_docs_gauge": retrieve_docs_gauge,
    }

    logger.info("OTEL metrics initialized (ObservableGauges + Counters); export endpoint: %s", endpoint)
    return _METRICS_SINGLETON


def shutdown_metrics() -> None:
    """Flush and shut down the active `MeterProvider`, if present.

    Attempts a best-effort `force_flush()` followed by `shutdown()`. Exceptions
    are logged and swallowed to avoid impacting application teardown.
    """
    global _PROVIDER
    if _PROVIDER is not None:
        try:
            _PROVIDER.force_flush()
        except Exception as e:
            logger.debug("OTEL force_flush failed: %s", e)
        try:
            _PROVIDER.shutdown()
        except Exception as e:
            logger.warning("OTEL shutdown raised: %s", e)
"""
OpenTelemetry-Tracing-Konfiguration für das GraphRAG-System.

Dieses Modul stellt Funktionen für die Initialisierung von OpenTelemetry-Tracing
und die Extraktion von Token-Metadaten aus Ollama-Antworten bereit.
"""
import os
from typing import Any, Tuple, Optional
try:
    import opentelemetry
    from opentelemetry import trace
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor
    from opentelemetry.sdk.trace.sampling import ParentBased, TraceIdRatioBased
    _HAS_SAMPLER = True
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

except ImportError:
    import subprocess, sys
    subprocess.check_call([
        sys.executable, "-m", "pip", "install",
        "opentelemetry-api==1.27.0",
        "opentelemetry-sdk==1.27.0",
        "opentelemetry-exporter-otlp==1.27.0"
    ])
    import opentelemetry
    from opentelemetry import trace
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor
    from opentelemetry.sdk.trace.sampling import ParentBased, TraceIdRatioBased
    _HAS_SAMPLER = True
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

tracer = trace.get_tracer("qa-api")
_TRACING_READY = False


def _coerce_response_metadata(resp: Any) -> Optional[dict]:
    """
    Konvertiert verschiedene Response-Metadaten-Formate in ein Dictionary.

    Akzeptiert:
      - ein Dictionary, das bereits response_metadata ist
      - ein Dictionary mit einem 'response_metadata' Dictionary
      - ein Objekt mit einem .response_metadata Dictionary
    """
    if isinstance(resp, dict):
        if "prompt_eval_count" in resp or "eval_count" in resp:
            return resp
        rm = resp.get("response_metadata")
        return rm if isinstance(rm, dict) else None
    rm = getattr(resp, "response_metadata", None)
    return rm if isinstance(rm, dict) else None


def extract_ollama_tokens(resp: Any) -> Tuple[int, int, int]:
    """
    Extrahiert Token-Zählungen aus einer Ollama-Antwort.

    Returns:
        Tuple[int, int, int]: (prompt_tokens, completion_tokens, total_tokens).

    Raises:
        ValueError: Wenn Token-Zählungen fehlen.
    """
    rm = _coerce_response_metadata(resp)
    if not isinstance(rm, dict):
        raise ValueError("response_metadata not present or not a dict (expected from Ollama).")
    prompt_tokens = int(rm.get("prompt_eval_count", 0))
    completion_tokens = int(rm.get("eval_count", 0))
    if prompt_tokens == 0 and completion_tokens == 0:
        raise ValueError("No Ollama token counts found in response_metadata.")
    return prompt_tokens, completion_tokens, prompt_tokens + completion_tokens


def setup_tracing(service_name: str = "qa-api") -> None:
    """
    Idempotente Initialisierung von OTLP/HTTP-Tracing zum Collector.

    Diese Funktion sollte einmal beim Prozessstart aufgerufen werden,
    VOR dem Aufruf von trace.get_tracer(...).

    Args:
        service_name: Der Name des Services für Tracing.
    """
    global tracer, _TRACING_READY
    if _TRACING_READY:
        return

    host = os.getenv("OTEL_CONNECTOR_HOST", "otel-collector")
    port = os.getenv("OTEL_CONNECTOR_PORT", "4318")
    endpoint = f"http://{host}:{port}/v1/traces"

    sampler = None
    if _HAS_SAMPLER:
        try:
            ratio = float(os.getenv("OTEL_TRACES_SAMPLER_ARG", "1.0"))
        except Exception:
            ratio = 1.0
        sampler = ParentBased(TraceIdRatioBased(ratio))

    provider = TracerProvider(
        resource=Resource.create({"service.name": service_name}),
        sampler=sampler,
    )
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
    trace.set_tracer_provider(provider)
    tracer = trace.get_tracer(service_name)
    _TRACING_READY = True

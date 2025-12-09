"""
Hilfsfunktionen für OpenTelemetry-Tracing.

Dieses Modul stellt Utility-Funktionen für die Arbeit mit
OpenTelemetry-Traces bereit.
"""
from opentelemetry import trace

def current_trace_id_hex() -> str:
    """
    Gibt die aktuelle Trace-ID als Hexadezimal-String zurück.

    Returns:
        str: Die Trace-ID als 32-stelliger Hexadezimal-String oder "no-trace"
             falls keine aktive Trace vorhanden ist.
    """
    span = trace.get_current_span()
    sc = span.get_span_context()
    if not sc or not sc.trace_id:
        return "no-trace"
    return f"{sc.trace_id:032x}"
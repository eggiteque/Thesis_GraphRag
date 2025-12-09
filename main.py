"""
Hauptanwendung für das GraphRAG-System.

Dieses Modul initialisiert die FastAPI-Anwendung mit OpenTelemetry-Tracing,
Metriken-Sammlung und CORS-Middleware. Es konfiguriert die Logging-Levels
für Drittanbieter-Bibliotheken und startet den Uvicorn-Server.
"""
import uvicorn
from contextlib import asynccontextmanager
from fastapi_offline import FastAPIOffline

from services.Observability.observability import setup_tracing
from services.Observability.telemetry_metrics import get_metrics, shutdown_metrics
from config.init_things import get_llm
from api.app import router as ai_router
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import os
import logging
import warnings


warnings.filterwarnings("ignore", message="Importing debug from langchain root module is no longer supported")
warnings.filterwarnings("ignore", category=UserWarning, module="langchain_core")

logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)
logging.getLogger("ragas").setLevel(logging.WARNING)
logging.getLogger("ragas._analytics").setLevel(logging.ERROR)
logging.getLogger("ragas.executor").setLevel(logging.ERROR)
logging.getLogger("ragas.prompt").setLevel(logging.ERROR)
logging.getLogger("neo4j").setLevel(logging.WARNING)
logging.getLogger("neo4j.io").setLevel(logging.WARNING)
logging.getLogger("neo4j.pool").setLevel(logging.WARNING)

os.environ.setdefault("OTEL_CONNECTOR_HOST", "localhost")
os.environ.setdefault("OTEL_CONNECTOR_PORT", "4318")

@asynccontextmanager
async def lifespan(app: FastAPIOffline):
    """
    Lebenszyklus-Manager für die FastAPI-Anwendung.
    
    Initialisiert OpenTelemetry-Tracing und Metriken beim Start
    und räumt Ressourcen beim Shutdown auf.
    
    Args:
        app: Die FastAPI-Anwendung.
    """
    setup_tracing(service_name="qa-api")
    _ = get_metrics()
    try:
        yield
    finally:
        try:
            llm = get_llm()
            await llm.aclose()
        except Exception:
            pass
        shutdown_metrics()

api = FastAPIOffline(lifespan=lifespan)
api.include_router(ai_router)

logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)
logging.getLogger("ragas").setLevel(logging.WARNING)
logging.getLogger("ragas._analytics").setLevel(logging.ERROR)
logging.getLogger("ragas.executor").setLevel(logging.ERROR)
logging.getLogger("ragas.prompt").setLevel(logging.ERROR)
logging.getLogger("neo4j").setLevel(logging.WARNING)
logging.getLogger("neo4j.io").setLevel(logging.WARNING)
logging.getLogger("neo4j.pool").setLevel(logging.WARNING)

frontend_dir = "./frontend/dist/spa/"
if os.path.exists(frontend_dir) and os.path.isdir(frontend_dir):
    api.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")
else:
    logging.getLogger("main").warning(f"Frontend directory '{frontend_dir}' not found. Frontend will not be served.")

api.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)

if __name__ == "__main__":
    uvicorn.run(api, host="0.0.0.0", port=5000)

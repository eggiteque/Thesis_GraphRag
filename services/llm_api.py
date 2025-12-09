"""
Ollama LLM-Client für das GraphRAG-System.

Dieses Modul stellt einen asynchronen Client für die Interaktion
mit einem Ollama-Server bereit.
"""
import httpx
import asyncio
import logging
import json
from typing import Optional, Type, List, Any
from pydantic import BaseModel

DEFAULT_EXTRACTION_MODE = "ollama_client"


class OllamaClient:
    """
    Asynchroner Client für die Interaktion mit einem Ollama-Server.

    Stellt Methoden bereit für:
    - Text-Generierung (synchron oder als Stream).
    - Parsing von JSON-formatierten Antworten.
    - Generierung strukturierter Ausgaben validiert gegen ein Pydantic-Modell.
    - Graceful Schließen des zugrundeliegenden HTTP-Clients.

    Args:
        model: Name des von Ollama bereitgestellten Modells (z.B. "gemma3:4b").
        base_url: Basis-URL des Ollama-Services (z.B. http://ollama:11434).
        timeout: HTTP-Request-Timeout in Millisekunden. Standardwert: 60000.
    """

    def __init__(self, model: str, base_url: str, timeout: int = 60000):
        self.model = model
        self.base_url = base_url.rstrip("/")
        timeout_seconds = timeout / 1000.0 if timeout < 1000000 else timeout
        timeout_obj = httpx.Timeout(timeout_seconds, connect=timeout_seconds, read=timeout_seconds, write=timeout_seconds, pool=timeout_seconds)
        self.client = httpx.AsyncClient(timeout=timeout_obj)

    async def generate(self, prompt: str, stream: bool = False) -> str:
        """
        Generiert eine Antwort vom Modell.

        Args:
            prompt: Eingabetext-Prompt.
            stream: Wenn True, wird die Antwort als Stream verarbeitet. Standardwert: False.

        Returns:
            str: Der generierte Antworttext.

        Raises:
            httpx.HTTPError: Wenn ein HTTP-Fehler beim Aufruf von Ollama auftritt.
            Exception: Für alle anderen unerwarteten Fehler.
        """
        try:
            response = await self.client.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": stream,
                    "keep_alive": -1,
                },
            )
            response.raise_for_status()
            if stream:
                return await self._collect_stream(response)
            return response.json().get("response", "")
        except httpx.HTTPError as e:
            logging.error("HTTP error calling Ollama: %s", str(e))
            raise
        except Exception as e:
            logging.error("Unexpected error: %s", str(e))
            raise

    async def _collect_stream(self, response: httpx.Response) -> str:
        """
        Sammelt Chunks einer gestreamten Antwort und kombiniert sie zu einem einzelnen String.

        Args:
            response: HTTP-Response-Objekt, das Text streamt.

        Returns:
            str: Verketteter Antworttext aus allen gestreamten Chunks.
        """
        collected = ""
        async for line in response.aiter_lines():
            if line.strip():
                try:
                    data = json.loads(line)
                    collected += data.get("response", "")
                except json.JSONDecodeError:
                    logging.warning("Failed to decode stream chunk")
        return collected

    def parse_json_response(self, text: str) -> dict:
        """
        Parst eine Modellantwort in ein JSON-Objekt.

        Bereinigt Code-Block-Marker (```json ... ```), falls vorhanden.

        Args:
            text: Roher Antworttext.

        Returns:
            dict: Geparstes JSON-Objekt oder {"error": "..."} bei Parsing-Fehler.
        """
        cleaned = text.strip().strip("```json").strip("```")
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            logging.warning("Failed to parse JSON from response")
            return {"error": "Failed to parse response"}

    async def aclose(self):
        """
        Schließt den zugrundeliegenden HTTP-Client.
        Sollte während des Anwendungs-Shutdowns aufgerufen werden.
        """
        await self.client.aclose()

    async def generate_structured_output(
        self, prompt: str, output_model: Type[BaseModel], images: List[Any]
    ) -> BaseModel:
        """
        Generiert strukturierte Ausgabe validiert gegen ein gegebenes Pydantic-Modell.

        - Sendet das JSON-Schema des Modells an Ollama als erwartetes Ausgabeformat.
        - Fügt optional Bilder für multimodale Aufgaben hinzu.
        - Gibt sowohl strukturierte Daten als auch Response-Metadaten zurück (Token-Zählungen, Dauer).

        Args:
            prompt: Eingabetext-Prompt.
            output_model: Pydantic-Modell, das die erwartete Struktur definiert.
            images: Optionale Bilder, die in die Anfrage aufgenommen werden sollen.

        Returns:
            dict: {
                "data": <validierte Pydantic-Modell-Instanz>,
                "response_metadata": {
                    "prompt_eval_count": int,
                    "eval_count": int,
                    "total_duration": int
                }
            }

        Raises:
            Exception: Wenn der HTTP-Request oder die Validierung fehlschlägt.
        """
        schema = output_model.model_json_schema()
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "format": schema,
            "temperature": 0.0,
            "keep_alive": -1,
        }
        if images:
            payload["images"] = images

        try:
            response = await self.client.post(f"{self.base_url}/api/generate", json=payload)
            response.raise_for_status()
            payload_json = response.json()

            resp_meta = {
                "prompt_eval_count": payload_json.get("prompt_eval_count"),
                "eval_count": payload_json.get("eval_count"),
                "total_duration": payload_json.get("total_duration"),
            }

            raw = payload_json.get("response", "")
            result = self.parse_json_response(raw)
            structured = (
                output_model.model_validate(result)
                if isinstance(result, dict)
                else output_model.model_validate_json(result)
            )

            return {"data": structured, "response_metadata": resp_meta}

        except Exception as e:
           raise RuntimeError(f"structured output decode failed: {e}") from e

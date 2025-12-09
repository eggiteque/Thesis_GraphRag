"""
RAGAS-Evaluation-Modul für das GraphRAG-System.

Dieses Modul stellt Adapter für Ollama-LLMs und Embeddings bereit,
um mit dem RAGAS-Evaluations-Framework zu arbeiten. Es implementiert
Faithfulness- und Answer-Relevancy-Metriken.
"""
import asyncio
import logging
import os
from typing import List, Dict, Any, Optional
import numpy as np

from ragas import evaluate
from ragas.dataset_schema import SingleTurnSample, EvaluationDataset
from ragas.metrics import Faithfulness

try:
    from ragas.run_config import RunConfig
    RAGAS_RUNCONFIG_AVAILABLE = True
except ImportError:
    RAGAS_RUNCONFIG_AVAILABLE = False
    RunConfig = None

log = logging.getLogger("ragas_eval")
log.setLevel(logging.INFO)

from ragas.llms.base import BaseRagasLLM
from ragas.embeddings.base import BaseRagasEmbeddings
from langchain_core.outputs import LLMResult, Generation
from config.init_things import get_embedding
import httpx

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://ollama:11434")


class RagasOllamaLLM(BaseRagasLLM):
    """
    Adapter für Ollama-LLM zur Verwendung mit RAGAS.

    Verwendet direkt httpx, um Event-Loop-Probleme zu vermeiden.
    """

    def __init__(self, model_name: str = "gemma3:4b", base_url: Optional[str] = None, warm_up: bool = True):
        """
        Initialisiert den RAGAS-Ollama-LLM-Adapter.

        Args:
            model_name: Name des zu verwendenden Modells.
            base_url: Basis-URL des Ollama-Servers (None = OLLAMA_BASE_URL verwenden).
            warm_up: Ob das Modell beim Start aufgewärmt werden soll.
        """
        super().__init__()
        self._model = model_name
        self._base_url = (base_url or OLLAMA_BASE_URL).rstrip("/")
        
        if warm_up:
            try:
                log.info(f"[RAGAS LLM] Warming up model {model_name} on {base_url}...")
                import httpx
                timeout = httpx.Timeout(300.0, connect=60.0, read=300.0, write=60.0, pool=60.0)
                with httpx.Client(timeout=timeout) as client:
                    response = client.post(
                        f"{self._base_url}/api/generate",
                        json={
                            "model": self._model,
                            "prompt": "warmup",
                            "stream": False,
                            "keep_alive": -1,
                        },
                    )
                    response.raise_for_status()
                    log.info(f"[RAGAS LLM] ✓ Model {model_name} warmed up and loaded")
            except Exception as e:
                log.warning(f"[RAGAS LLM] Warm-up failed for {model_name}: {e} (model will load on first request)")

    def _ensure_text(self, x: Any) -> str:
        """
        Stellt sicher, dass der Eingabewert zu Text konvertiert wird.

        Args:
            x: Eingabewert (kann String oder Objekt mit to_string-Methode sein).

        Returns:
            str: Konvertierter Text-String.
        """
        return (x.to_string() if hasattr(x, "to_string") else str(x or "")).strip()

    def generate_text(self, prompt, **kwargs) -> LLMResult:
        """
        Synchrone Generierung für RAGAS mit Retry-Logik für transiente Fehler.

        Wird von asyncio.to_thread() durch RAGAS aufgerufen.

        Args:
            prompt: Der Eingabe-Prompt.
            **kwargs: Zusätzliche Argumente (n, num_completions, etc.).

        Returns:
            LLMResult: Ergebnis mit Generierungen.
        """
        text = self._ensure_text(prompt)
        log.info(f"[RAGAS LLM] Generating text (prompt length: {len(text)})")
        
        n = int(kwargs.get("n") or kwargs.get("num_completions") or 1)
        inner: List[Generation] = []
        
        for i in range(max(1, n)):
            log.info(f"[RAGAS LLM] Generation {i+1}/{n}")
            
            max_retries = 3
            retry_delay = 2.0
            last_error = None
            
            for attempt in range(max_retries):
                try:
                    import httpx
                    import time
                    
                    timeout = httpx.Timeout(600.0, connect=60.0, read=600.0, write=60.0, pool=60.0)
                    
                    with httpx.Client(timeout=timeout) as client:
                        response = client.post(
                            f"{self._base_url}/api/generate",
                            json={
                                "model": self._model,
                                "prompt": text,
                                "stream": False,
                                "keep_alive": -1,
                            },
                        )
                        
                        if response.status_code >= 500:
                            if attempt < max_retries - 1:
                                wait_time = retry_delay * (2 ** attempt)
                                log.warning(
                                    f"RAGAS LLM generation {i+1} got HTTP {response.status_code} "
                                    f"(attempt {attempt + 1}/{max_retries}), retrying in {wait_time:.1f}s..."
                                )
                                time.sleep(wait_time)
                                continue
                            else:
                                response.raise_for_status()
                        
                        response.raise_for_status()
                        out = response.json().get("response", "")
                    
                    log.info(f"[RAGAS LLM] Generation completed (output length: {len(str(out))})")
                    
                    gen = Generation(
                        text=str(out or "").strip(),
                        generation_info={"finish_reason": "stop"}
                    )
                    inner.append(gen)
                    break
                    
                except httpx.HTTPStatusError as e:
                    last_error = e
                    if e.response.status_code >= 500 and attempt < max_retries - 1:
                        wait_time = retry_delay * (2 ** attempt)
                        log.warning(
                            f"RAGAS LLM generation {i+1} got HTTP {e.response.status_code} "
                            f"(attempt {attempt + 1}/{max_retries}), retrying in {wait_time:.1f}s..."
                        )
                        time.sleep(wait_time)
                        continue
                    else:
                        log.error(f"RAGAS LLM generation {i+1} failed with HTTP {e.response.status_code}: {e}")
                        inner.append(Generation(
                            text="",
                            generation_info={"finish_reason": "error", "error": f"HTTP {e.response.status_code}: {str(e)}"}
                        ))
                        break
                        
                except Exception as e:
                    last_error = e
                    log.error(f"RAGAS LLM generation {i+1} failed: {e}", exc_info=True)
                    inner.append(Generation(
                        text="",
                        generation_info={"finish_reason": "error", "error": str(e)}
                    ))
                    break
        
        log.info(f"[RAGAS LLM] All {len(inner)} generations completed")
        return LLMResult(generations=[inner])

    async def agenerate_text(self, prompt, **kwargs) -> LLMResult:
        """
        Asynchrone Generierung für RAGAS mit Retry-Logik für transiente Fehler.

        Args:
            prompt: Der Eingabe-Prompt.
            **kwargs: Zusätzliche Argumente (n, num_completions, etc.).

        Returns:
            LLMResult: Ergebnis mit Generierungen.
        """
        text = self._ensure_text(prompt)
        log.info(f"[RAGAS LLM] Async generating text (prompt length: {len(text)})")
        
        n = int(kwargs.get("n") or kwargs.get("num_completions") or 1)
        inner: List[Generation] = []
        
        for i in range(max(1, n)):
            log.info(f"[RAGAS LLM] Async generation {i+1}/{n}")
            
            max_retries = 3
            retry_delay = 2.0
            last_error = None
            
            for attempt in range(max_retries):
                try:
                    timeout = httpx.Timeout(600.0, connect=60.0, read=600.0, write=60.0, pool=60.0)
                    
                    async with httpx.AsyncClient(timeout=timeout) as client:
                        response = await asyncio.wait_for(
                            client.post(
                                f"{self._base_url}/api/generate",
                                json={
                                    "model": self._model,
                                    "prompt": text,
                                    "stream": False,
                                    "keep_alive": -1,
                                },
                            ),
                            timeout=600.0
                        )
                        
                        if response.status_code >= 500:
                            if attempt < max_retries - 1:
                                wait_time = retry_delay * (2 ** attempt)
                                log.warning(
                                    f"RAGAS async LLM generation {i+1} got HTTP {response.status_code} "
                                    f"(attempt {attempt + 1}/{max_retries}), retrying in {wait_time:.1f}s..."
                                )
                                await asyncio.sleep(wait_time)
                                continue
                            else:
                                response.raise_for_status()
                        
                        response.raise_for_status()
                        out = response.json().get("response", "")
                    
                    log.info(f"[RAGAS LLM] Async generation completed (output length: {len(str(out))})")
                    
                    gen = Generation(
                        text=str(out or "").strip(),
                        generation_info={"finish_reason": "stop"}
                    )
                    inner.append(gen)
                    break
                    
                except httpx.HTTPStatusError as e:
                    last_error = e
                    if e.response.status_code >= 500 and attempt < max_retries - 1:
                        wait_time = retry_delay * (2 ** attempt)
                        log.warning(
                            f"RAGAS async LLM generation {i+1} got HTTP {e.response.status_code} "
                            f"(attempt {attempt + 1}/{max_retries}), retrying in {wait_time:.1f}s..."
                        )
                        await asyncio.sleep(wait_time)
                        continue
                    else:
                        log.error(f"RAGAS async LLM generation {i+1} failed with HTTP {e.response.status_code}: {e}")
                        inner.append(Generation(
                            text="",
                            generation_info={"finish_reason": "error", "error": f"HTTP {e.response.status_code}: {str(e)}"}
                        ))
                        break
                        
                except asyncio.TimeoutError:
                    last_error = "Timeout"
                    if attempt < max_retries - 1:
                        wait_time = retry_delay * (2 ** attempt)
                        log.warning(
                            f"RAGAS async LLM generation {i+1} timed out "
                            f"(attempt {attempt + 1}/{max_retries}), retrying in {wait_time:.1f}s..."
                        )
                        await asyncio.sleep(wait_time)
                        continue
                    else:
                        log.error(f"RAGAS async LLM generation {i+1} timed out after {max_retries} attempts")
                        inner.append(Generation(
                            text="",
                            generation_info={"finish_reason": "timeout"}
                        ))
                        break
                        
                except Exception as e:
                    last_error = e
                    log.error(f"RAGAS async LLM generation {i+1} failed: {e}", exc_info=True)
                    inner.append(Generation(
                        text="",
                        generation_info={"finish_reason": "error", "error": str(e)}
                    ))
                    break
        
        log.info(f"[RAGAS LLM] All {len(inner)} async generations completed")
        return LLMResult(generations=[inner])

    def is_finished(self, response: LLMResult) -> bool:
        """
        Prüft, ob die Generierung abgeschlossen ist.

        Args:
            response: Das LLMResult-Objekt.

        Returns:
            bool: Immer True (Generierung ist immer abgeschlossen).
        """
        return True


class RagasLocalEmbeddings(BaseRagasEmbeddings):
    """
    Adapter für lokale Embeddings zur Verwendung mit RAGAS.
    """

    def __init__(self):
        """Initialisiert den RAGAS-Embeddings-Adapter."""
        super().__init__()
        self._emb = get_embedding()

    def embed_query(self, text: str) -> List[float]:
        """
        Erstellt ein Embedding für eine einzelne Abfrage.

        Args:
            text: Der zu embeddende Text.

        Returns:
            List[float]: Das Embedding als Liste von Floats.

        Raises:
            NotImplementedError: Wenn der Embedder keine embed_query/embed_documents-Methode hat.
        """
        if hasattr(self._emb, "embed_query"):
            return list(self._emb.embed_query(text))
        if hasattr(self._emb, "embed_documents"):
            return list(self._emb.embed_documents([text])[0])
        raise NotImplementedError("Embedder lacks embed_query/embed_documents")

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Erstellt Embeddings für mehrere Dokumente.

        Args:
            texts: Liste von Texten zum Embedden.

        Returns:
            List[List[float]]: Liste von Embeddings.
        """
        if hasattr(self._emb, "embed_documents"):
            return [list(v) for v in self._emb.embed_documents(texts)]
        return [list(self._emb.embed_query(t)) for t in texts]

    async def aembed_query(self, text: str) -> List[float]:
        """
        Asynchrones Embedding für eine einzelne Abfrage.

        Args:
            text: Der zu embeddende Text.

        Returns:
            List[float]: Das Embedding als Liste von Floats.
        """
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(self.embed_query, text),
                timeout=60.0
            )
        except asyncio.TimeoutError:
            log.error("RAGAS embedding query timed out after 60s")
            return []
        except Exception as e:
            log.warning(f"RAGAS embedding query failed: {e}")
            return []

    async def aembed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Asynchrones Embedding für mehrere Dokumente.

        Args:
            texts: Liste von Texten zum Embedden.

        Returns:
            List[List[float]]: Liste von Embeddings.
        """
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(self.embed_documents, texts),
                timeout=120.0
            )
        except asyncio.TimeoutError:
            log.error("RAGAS embedding documents timed out after 120s")
            return []
        except Exception as e:
            log.warning(f"RAGAS embedding documents failed: {e}")
            return []


_evaluator_llm = RagasOllamaLLM(model_name="gemma3:4b", base_url=None, warm_up=True)
_evaluator_emb = RagasLocalEmbeddings()

_relevancy_llm = None


def _build_metrics() -> List[Any]:
    """
    Erstellt Liste von RAGAS-Metriken - nur Faithfulness.

    Returns:
        List[Any]: Liste von RAGAS-Metriken.
    """
    return [
        Faithfulness(llm=_evaluator_llm),
    ]


def _is_finite_number(v: Any) -> bool:
    """
    Prüft, ob ein Wert eine endliche Zahl ist (nicht None, NaN oder inf).

    Args:
        v: Der zu prüfende Wert.

    Returns:
        bool: True wenn der Wert eine endliche Zahl ist, sonst False.
    """
    try:
        import numpy as np
        if isinstance(v, (np.floating, np.integer)):
            if np.isnan(v) or np.isinf(v):
                return False
            return True
        if hasattr(v, 'isna') and v.isna().any() if hasattr(v, 'any') else v.isna():
            return False
    except:
        pass
    
    try:
        f = float(v)
        if f != f:
            return False
        if f in (float("inf"), float("-inf")):
            return False
        return True
    except Exception:
        return False


def _extract_first_row(result: Any) -> Dict[str, Any]:
    """
    Extrahiert die erste Zeile der Ergebnisse aus der RAGAS-Ausgabe.

    Args:
        result: Das RAGAS-Ergebnis-Objekt.

    Returns:
        Dict[str, Any]: Dictionary mit den Metriken-Werten der ersten Zeile.
    """
    try:
        if hasattr(result, "to_pandas"):
            df = result.to_pandas()
            if getattr(df, "empty", True) is False:
                return dict(df.iloc[0].items())
    except Exception:
        pass

    try:
        if hasattr(result, "scores"):
            s = result.scores
            if isinstance(s, list) and s:
                return s[0] or {}
            if hasattr(s, "empty") and not s.empty:
                return s.iloc[0].to_dict()
    except Exception:
        pass

    try:
        if isinstance(result, dict):
            scores = result.get("scores") or []
            if isinstance(scores, list) and scores:
                return scores[0] or {}
    except Exception:
        pass

    return {}


ANSWER_RELEVANCY_LLM_MODEL = os.getenv("ANSWER_RELEVANCY_LLM_MODEL", "gemma3:12b")


def _get_relevancy_llm() -> RagasOllamaLLM:
    """
    Ruft die globale Answer-Relevancy-LLM-Instanz ab oder erstellt sie (beim Start aufgewärmt).

    Returns:
        RagasOllamaLLM: Die LLM-Instanz für Answer Relevancy.
    """
    global _relevancy_llm
    if _relevancy_llm is None:
        model_name = ANSWER_RELEVANCY_LLM_MODEL
        log.info(f"[RAGAS] Initializing answer relevancy LLM ({model_name}) at startup...")
        _relevancy_llm = RagasOllamaLLM(
            model_name=model_name,
            base_url=None,
            warm_up=True
        )
        log.info(f"[RAGAS] ✓ Answer relevancy LLM ({model_name}) ready")
    return _relevancy_llm


try:
    _get_relevancy_llm()
except Exception as e:
    log.warning(f"[RAGAS] Failed to warm up answer relevancy LLM at startup: {e}")
    log.warning("[RAGAS] Model will be loaded on first use (may cause delay)")




async def compute_answer_relevancy_ragas(
    question: str,
    answer: str,
    contexts: List[str],
    llm_model: Optional[str] = None,
) -> float:
    """
    Berechnet Answer Relevancy mit RAGAS ResponseRelevancy-Metrik.

    Verwendet ein LLM, um zu bewerten, wie relevant die Antwort zur Frage ist.
    Langsamer als Embedding-basierter Ansatz, aber potenziell genauer.

    Args:
        question: Die Eingabefrage.
        answer: Die generierte Antwort.
        contexts: Liste von abgerufenen Kontext-Strings (erforderlich für RAGAS).
        llm_model: Optionaler LLM-Modellname (Standard: ANSWER_RELEVANCY_LLM_MODEL).

    Returns:
        float: Answer-Relevancy-Score (0.0 bis 1.0).
    """
    try:
        from ragas.metrics import ResponseRelevancy
        
        model_name = llm_model or ANSWER_RELEVANCY_LLM_MODEL
        log.info(f"[Answer Relevancy] Computing using RAGAS ResponseRelevancy (LLM: {model_name})...")
        
        if model_name == ANSWER_RELEVANCY_LLM_MODEL:
            relevancy_llm = _get_relevancy_llm()
        else:
            log.info(f"[Answer Relevancy] Using different model ({model_name}), creating new instance...")
            relevancy_llm = RagasOllamaLLM(model_name=model_name, base_url=None, warm_up=True)
        
        metric = ResponseRelevancy(llm=relevancy_llm, embeddings=_evaluator_emb)
        
        sample = SingleTurnSample(
            user_input=question or "",
            response=answer or "",
            retrieved_contexts=contexts or [],
            reference=None,
        )
        dataset = EvaluationDataset(samples=[sample])
        
        result = evaluate(
            dataset=dataset,
            metrics=[metric],
            llm=relevancy_llm,
            embeddings=_evaluator_emb,
            show_progress=False,
            raise_exceptions=False,
        )
        
        row = _extract_first_row(result)
        relevancy_value = None
        
        for key in ["answer_relevancy", "response_relevancy", "answer_relevance", "ResponseRelevancy"]:
            v = row.get(key)
            if v is not None and _is_finite_number(v):
                relevancy_value = float(v)
                log.info(f"[Answer Relevancy] ✓ answer_relevancy = {relevancy_value:.4f} (RAGAS, LLM: {model_name})")
                break
        
        if relevancy_value is not None:
            return relevancy_value
        else:
            log.warning(f"[Answer Relevancy] RAGAS failed to compute relevancy. Available keys: {list(row.keys())}")
            return 0.5
        
    except Exception as e:
        log.warning(f"[Answer Relevancy] RAGAS computation failed: {e}", exc_info=True)
        return 0.5


async def compute_answer_relevancy_simple(
    question: str,
    answer: str,
    contexts: Optional[List[str]] = None,
    llm_model: Optional[str] = None,
) -> float:
    """
    Berechnet Answer Relevancy ausschließlich mit RAGAS ResponseRelevancy-Metrik.

    Args:
        question: Die Eingabefrage.
        answer: Die generierte Antwort.
        contexts: Liste von Kontexten (erforderlich für RAGAS).
        llm_model: Optionaler LLM-Modellname (Standard: ANSWER_RELEVANCY_LLM_MODEL).

    Returns:
        float: Answer-Relevancy-Score (0.0 bis 1.0).
    """
    if not contexts:
        log.warning("[Answer Relevancy] RAGAS method requires contexts, cannot compute")
        return None
    
    return await compute_answer_relevancy_ragas(question, answer, contexts, llm_model)


async def compute_ragas_scores(
    question: str,
    answer: str,
    contexts: List[str],
    ground_truth: Optional[str] = None,
    timeout: Optional[float] = 300.0,
) -> Dict[str, float]:
    """
    Berechnet RAGAS-Metriken ausschließlich mit RAGAS.

    - Faithfulness: Verwendet RAGAS Faithfulness-Metrik
    - Answer Relevancy: Verwendet RAGAS ResponseRelevancy-Metrik

    Args:
        question: Die Eingabefrage.
        answer: Die generierte Antwort.
        contexts: Liste von abgerufenen Kontext-Strings.
        ground_truth: Optionale Referenzantwort (wird nicht verwendet).
        timeout: Maximale Zeit in Sekunden für Evaluation (Standard: 5 Minuten).

    Returns:
        Dict[str, float]: Dictionary mit 'faithfulness' und 'answer_relevancy' Scores (0.0 bis 1.0).
    """
    if not question or not answer or not contexts:
        log.debug("Skipping RAGAS: empty question, answer, or contexts")
        return {}

    try:
        validated_contexts = []
        for i, ctx in enumerate(contexts):
            if isinstance(ctx, dict):
                log.warning(f"[RAGAS] Context {i} is dict, extracting page_content...")
                validated_contexts.append(str(ctx.get("page_content", str(ctx))))
            elif isinstance(ctx, list):
                log.warning(f"[RAGAS] Context {i} is list, converting to string...")
                validated_contexts.append(str(ctx))
            else:
                validated_contexts.append(str(ctx))
        
        contexts = validated_contexts
        
        sample = SingleTurnSample(
            user_input=question or "",
            response=answer or "",
            retrieved_contexts=contexts or [],
            reference=None,
        )
        dataset = EvaluationDataset(samples=[sample])
        metrics = _build_metrics()
        
        if not metrics:
            log.warning("No RAGAS metrics available")
            return {}

        eval_kwargs = {
            "dataset": dataset,
            "metrics": metrics,
            "llm": _evaluator_llm,
            "embeddings": _evaluator_emb,
            "show_progress": False,
            "raise_exceptions": False,
        }
        
        if RAGAS_RUNCONFIG_AVAILABLE:
            try:
                run_config_timeout = timeout if timeout is not None else 300.0
                run_config = RunConfig(
                    timeout=run_config_timeout,
                    max_retries=3,
                    max_wait=60,
                    max_workers=1,
                )
                eval_kwargs["run_config"] = run_config
                log.info(f"[RAGAS] Configured RunConfig: timeout={run_config.timeout}s, max_workers=1")
            except Exception as e:
                log.warning(f"Could not create RunConfig: {e}")
        
        log.info(f"[RAGAS] Starting evaluation:")
        log.info(f"  - Contexts: {len(contexts)}")
        log.info(f"  - Answer length: {len(answer)}")
        log.info(f"  - Question preview: {question[:100]}...")
        log.info(f"  - Metrics: {[m.__class__.__name__ for m in metrics]}")
        log.info(f"  - Timeout: {timeout}s")
        
        import time
        start = time.time()
        
        async def progress_indicator():
            """Protokolliert Fortschritt alle 30 Sekunden."""
            while True:
                await asyncio.sleep(30)
                elapsed = time.time() - start
                log.info(f"[RAGAS] Still running... ({elapsed:.1f}s elapsed)")
        
        progress_task = asyncio.create_task(progress_indicator())
        
        try:
            import inspect
            if inspect.iscoroutinefunction(evaluate):
                log.info("[RAGAS] Using async evaluate()")
                timeout_val = timeout if timeout is not None else 300.0
                result = await asyncio.wait_for(
                    evaluate(**eval_kwargs),
                    timeout=timeout_val
                )
            else:
                log.info("[RAGAS] Using sync evaluate() in thread pool")
                timeout_val = timeout if timeout is not None else 300.0
                result = await asyncio.wait_for(
                    asyncio.to_thread(evaluate, **eval_kwargs),
                    timeout=timeout_val
                )
            
            elapsed = time.time() - start
            log.info(f"[RAGAS] ✓ Evaluation completed in {elapsed:.1f}s")
            
        except asyncio.TimeoutError:
            elapsed = time.time() - start
            log.error(f"[RAGAS] ✗ Evaluation timed out after {elapsed:.1f}s")
            return {}
        finally:
            progress_task.cancel()
            try:
                await progress_task
            except asyncio.CancelledError:
                pass
        
        log.info("[RAGAS] Extracting scores...")
        row = _extract_first_row(result)
        
        out: Dict[str, float] = {}
        
        faithfulness_value = None
        for key in ["faithfulness", "Faithfulness", "faithfulness_score"]:
            v = row.get(key)
            if v is not None:
                if hasattr(v, 'iloc'):
                    v = v.iloc[0] if len(v) > 0 else None
                elif hasattr(v, 'item'):
                    try:
                        v = v.item()
                    except:
                        pass
                
                if _is_finite_number(v):
                    faithfulness_value = float(v)
                    log.info(f"[RAGAS] ✓ faithfulness = {faithfulness_value:.4f} (from key '{key}')")
                    break
        
        if faithfulness_value is not None:
            out["faithfulness"] = faithfulness_value
        else:
            raw_value = row.get("faithfulness")
            log.warning(f"[RAGAS] No valid faithfulness score found (RAGAS may have failed to parse output).")
            if raw_value is not None:
                log.warning(f"  - Raw value: {raw_value} (type: {type(raw_value)})")
                log.warning(f"  - Is finite number: {_is_finite_number(raw_value)}")
                if hasattr(raw_value, 'iloc'):
                    try:
                        scalar = raw_value.iloc[0] if len(raw_value) > 0 else None
                        log.warning(f"  - Extracted scalar: {scalar} (type: {type(scalar)})")
                    except:
                        pass
            else:
                log.warning(f"  - Raw value: None")
            log.warning(f"  - Available keys: {list(row.keys())}")
            for key, val in row.items():
                if key not in ["user_input", "retrieved_contexts", "response"]:
                    if _is_finite_number(val):
                        log.info(f"  - Found numeric value in '{key}': {val}")
                    elif val is not None:
                        log.debug(f"  - Non-numeric value in '{key}': {val} (type: {type(val)})")
        
        try:
            answer_relevancy = await compute_answer_relevancy_ragas(question, answer, contexts)
            if answer_relevancy is not None:
                out["answer_relevancy"] = answer_relevancy
        except Exception as e:
            log.warning(f"[Answer Relevancy] Failed to compute: {e}")
        
        return out
        
    except Exception as e:
        log.error(f"[RAGAS] Error computing scores: {e}", exc_info=True)
        return {}
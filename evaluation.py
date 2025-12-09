import asyncio
import json
from typing import Any, Dict, List, Optional
from pathlib import Path

import httpx
import pandas as pd
from tqdm.asyncio import tqdm_asyncio

API_URL = "http://localhost:5000/verification/stream"
EXCEL_PATH = "fragenkatalog - Kopie.xlsx"

# Output paths
CSV_OUT_WIDE = "evaluation_results_ragas_per_generation3.csv"
PARQUET_OUT_WIDE = "evaluation_results_ragas_per_generation3.parquet"
CSV_OUT_LONG = "evaluation_results_by_retrieval3.csv"
PARQUET_OUT_LONG = "evaluation_results_by_retrieval3.parquet"

CHECKPOINT_FILE = "evaluation_checkpoint3.json"

MAX_CONCURRENT_REQUESTS = 5
REQUEST_TIMEOUT = 600.0


class EvaluationCheckpoint:
    """Manages checkpointing to resume interrupted evaluations."""
    
    def __init__(self, checkpoint_file: str = CHECKPOINT_FILE):
        self.checkpoint_file = Path(checkpoint_file)
        self.completed_ids = set()
        self.load()
    
    def load(self):
        if self.checkpoint_file.exists():
            with open(self.checkpoint_file, 'r') as f:
                data = json.load(f)
                self.completed_ids = set(data.get('completed_ids', []))
    
    def save(self):
        with open(self.checkpoint_file, 'w') as f:
            json.dump({'completed_ids': list(self.completed_ids)}, f)
    
    def mark_completed(self, question_id: str):
        self.completed_ids.add(question_id)
        self.save()
    
    def is_completed(self, question_id: str) -> bool:
        return question_id in self.completed_ids
    
    def clear(self):
        if self.checkpoint_file.exists():
            self.checkpoint_file.unlink()
        self.completed_ids.clear()


def _dedupe_preserve_order(seq: List[Any]) -> List[Any]:
    """Remove duplicates while preserving order."""
    seen = set()
    out = []
    for x in seq:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def _new_generation_metrics(
    question: str, chat_id: str, language: str, generation_index: int
) -> Dict[str, Any]:
    """Base structure for one generation with all three retrieval methods."""
    return {
        "question": question,
        "chat_id": chat_id,
        "language": language,
        "generation_index": generation_index,
        "is_final_generation": False,
        "trace_id": None,
        "status": None,
        "error_message": None,
        "binary_score": None,
        "missing_aspects": None,
        # Store data for each retrieval method
        "vector": {},
        "graph": {},
        "hybrid": {},
    }


def _extract_answer_from_generation(content: str) -> Dict[str, str]:
    """Extract all three answers from the generation content."""
    try:
        parsed = json.loads(content)
        if isinstance(parsed, dict):
            return {
                "vector": parsed.get("vector", {}).get("answer", ""),
                "graph": parsed.get("graph", {}).get("answer", ""),
                "hybrid": parsed.get("hybrid", {}).get("answer", ""),
            }
    except (json.JSONDecodeError, AttributeError):
        pass
    return {"vector": "", "graph": "", "hybrid": ""}


def _extract_hallucination_data(payload: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Extract hallucination details for each retrieval method."""
    result = {
        "vector": {},
        "graph": {},
        "hybrid": {},
    }
    
    # First try per-method hallucination details (new format)
    h_by_method = payload.get("hallucination_details_by_method", {})
    if isinstance(h_by_method, dict):
        for method in ["vector", "graph", "hybrid"]:
            if method in h_by_method:
                method_details = h_by_method[method]
                if isinstance(method_details, dict):
                    binary_score = method_details.get("binary_score")
                    result[method]["hallucination_binary"] = binary_score
                    result[method]["hallucination_binary_score"] = binary_score  # Also store as binary_score for consistency
                    grounded = method_details.get("grounded_statements")
                    total = method_details.get("total_statements")
                    if grounded is not None:
                        try:
                            result[method]["hallucination_grounded_statements"] = int(grounded)
                        except (ValueError, TypeError):
                            result[method]["hallucination_grounded_statements"] = 0
                    if total is not None:
                        try:
                            result[method]["hallucination_total_statements"] = int(total)
                        except (ValueError, TypeError):
                            result[method]["hallucination_total_statements"] = 0
                    result[method]["hallucination_statement_details"] = method_details.get("statement_details", [])
                    
                    # Extract context sentences and chunks from statement details
                    statement_details = method_details.get("statement_details", [])
                    ctx_sentences = []
                    ctx_chunks = []
                    
                    for stmt in statement_details:
                        if not isinstance(stmt, dict):
                            continue
                        # Collect context from sources
                        for src in stmt.get("sources", []):
                            if not isinstance(src, dict):
                                continue
                            s = src.get("sentence")
                            c = src.get("chunk")
                            if isinstance(s, str) and s.strip():
                                ctx_sentences.append(s.strip())
                            if isinstance(c, str) and c.strip():
                                ctx_chunks.append(c.strip())
                    
                    if ctx_sentences:
                        result[method]["retrieved_context_sentences"] = _dedupe_preserve_order(ctx_sentences)
                    if ctx_chunks:
                        result[method]["retrieved_context_chunks"] = _dedupe_preserve_order(ctx_chunks)
    
    # Also extract individual hallucination fields
    for method in ["vector", "graph", "hybrid"]:
        binary_key = f"{method}_hallucination_binary"
        if binary_key in payload:
            binary_value = payload[binary_key]
            result[method]["hallucination_binary"] = binary_value
            result[method]["hallucination_binary_score"] = binary_value  # Also store as binary_score
        
        binary_score_key = f"{method}_hallucination_binary_score"
        if binary_score_key in payload:
            result[method]["hallucination_binary_score"] = payload[binary_score_key]
            if "hallucination_binary" not in result[method]:
                result[method]["hallucination_binary"] = payload[binary_score_key]
        
        grounded_key = f"{method}_hallucination_grounded"
        if grounded_key in payload:
            try:
                result[method]["hallucination_grounded_statements"] = int(payload[grounded_key])
            except (ValueError, TypeError):
                result[method]["hallucination_grounded_statements"] = 0
        total_key = f"{method}_hallucination_total"
        if total_key in payload:
            try:
                result[method]["hallucination_total_statements"] = int(payload[total_key])
            except (ValueError, TypeError):
                result[method]["hallucination_total_statements"] = 0
    
    # Fallback to old format (backward compatibility)
    h_details = payload.get("hallucination_details")
    if h_details and not any(result[m] for m in ["vector", "graph", "hybrid"]):
        # Parse if string
        if isinstance(h_details, str):
            try:
                h_details = json.loads(h_details)
            except json.JSONDecodeError:
                return result
        
        if isinstance(h_details, dict):
            # Extract statement details and organize by method
            statement_details = h_details.get("statement_details", [])
            
            for method in ["vector", "graph", "hybrid"]:
                method_statements = []
                ctx_sentences = []
                ctx_chunks = []
                
                for stmt in statement_details:
                    if not isinstance(stmt, dict):
                        continue
                    
                    # Filter by method if available
                    stmt_method = stmt.get("retrieval_method")
                    if stmt_method and stmt_method != method:
                        continue
                    
                    method_statements.append(stmt)
                    
                    # Collect context
                    for src in stmt.get("sources", []):
                        if not isinstance(src, dict):
                            continue
                        s = src.get("sentence")
                        c = src.get("chunk")
                        if isinstance(s, str) and s.strip():
                            ctx_sentences.append(s.strip())
                        if isinstance(c, str) and c.strip():
                            ctx_chunks.append(c.strip())
                
                if ctx_sentences:
                    result[method]["retrieved_context_sentences"] = _dedupe_preserve_order(ctx_sentences)
                if ctx_chunks:
                    result[method]["retrieved_context_chunks"] = _dedupe_preserve_order(ctx_chunks)
                
                # Extract binary score if present
                if "binary_score" in h_details:
                    result[method]["hallucination_binary_score"] = h_details["binary_score"]
                
                # Extract grounded/total statements
                if "grounded_statements" in h_details:
                    result[method]["hallucination_grounded_statements"] = h_details["grounded_statements"]
                if "total_statements" in h_details:
                    result[method]["hallucination_total_statements"] = h_details["total_statements"]
    
    return result


def _extract_ragas_scores(payload: Dict[str, Any]) -> Dict[str, Dict[str, float]]:
    """Extract RAGAS scores for each retrieval method."""
    result = {
        "vector": {},
        "graph": {},
        "hybrid": {},
    }
    
    # First try method-specific scores
    ragas_by_method = payload.get("ragas_scores_by_method", {})
    if isinstance(ragas_by_method, dict):
        for method in ["vector", "graph", "hybrid"]:
            method_scores = ragas_by_method.get(method, {})
            if isinstance(method_scores, dict):
                for metric_name, value in method_scores.items():
                    if value is not None:
                        result[method][f"ragas_{metric_name}"] = value
    
    # Also check for method_ragas_metric format in top-level payload
    for key, value in payload.items():
        if not key.endswith("_ragas_faithfulness") and not key.endswith("_ragas_answer_relevancy"):
            continue
        
        for method in ["vector", "graph", "hybrid"]:
            if key.startswith(f"{method}_ragas_"):
                metric_name = key.replace(f"{method}_ragas_", "")
                if value is not None:
                    result[method][f"ragas_{metric_name}"] = value
    
    # Fallback to general ragas_scores if no method-specific scores found
    if not any(result[m] for m in ["vector", "graph", "hybrid"]):
        general_scores = payload.get("ragas_scores", {})
        if isinstance(general_scores, dict):
            for method in ["vector", "graph", "hybrid"]:
                for metric_name, value in general_scores.items():
                    if value is not None:
                        result[method][f"ragas_{metric_name}"] = value
    
    return result


async def run_single_question(
    client: httpx.AsyncClient,
    question: str,
    language: str = "de",
    chat_id: str = "eval",
) -> List[Dict[str, Any]]:
    """Run one full QA pipeline via /verification/stream."""
    params = {
        "question": question,
        "language": language,
        "chat_id": chat_id,
    }

    generations: List[Dict[str, Any]] = []
    generation_index = 0
    current = _new_generation_metrics(question, chat_id, language, generation_index)
    has_seen_generation = False

    try:
        async with client.stream("GET", API_URL, params=params) as response:
            async for line in response.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue

                raw = line.replace("data:", "", 1).strip()
                if not raw:
                    continue

                try:
                    payload = json.loads(raw)
                except json.JSONDecodeError:
                    continue

                # Detect new generation iteration
                has_answer_fields = any(key in payload for key in ["answer", "vector_answer", "graph_answer", "hybrid_answer"])
                # Ensure we safely get dicts
                vector_dict = current.get("vector") if isinstance(current.get("vector"), dict) else {}
                graph_dict = current.get("graph") if isinstance(current.get("graph"), dict) else {}
                hybrid_dict = current.get("hybrid") if isinstance(current.get("hybrid"), dict) else {}
                current_has_answers = any([
                    vector_dict.get("answer"),
                    graph_dict.get("answer"),
                    hybrid_dict.get("answer")
                ])
                
                if has_answer_fields and has_seen_generation and current_has_answers:
                    generations.append(current)
                    generation_index += 1
                    current = _new_generation_metrics(question, chat_id, language, generation_index)
                    if generations:
                        prev_trace_id = generations[-1].get("trace_id")
                        if prev_trace_id:
                            current["trace_id"] = prev_trace_id
                
                if has_answer_fields:
                    has_seen_generation = True

                # Extract trace_id
                if "trace_id" in payload and current["trace_id"] is None:
                    current["trace_id"] = payload["trace_id"]

                # Extract status
                if "status" in payload:
                    current["status"] = payload["status"]
                    if payload["status"] == "error":
                        current["error_message"] = payload.get("error")
                    if payload["status"] in ("complete", "error"):
                        break

                # Extract answers from generation node
                if "answer" in payload:
                    # This should be the JSON with all three answers
                    try:
                        all_answers = json.loads(payload["answer"])
                        if isinstance(all_answers, dict):
                            for method in ["vector", "graph", "hybrid"]:
                                if method in all_answers:
                                    method_data = all_answers[method]
                                    if isinstance(method_data, dict):
                                        current[method]["answer"] = method_data.get("answer", "")
                    except (json.JSONDecodeError, TypeError):
                        # Fallback: treat as hybrid answer
                        current["hybrid"]["answer"] = payload["answer"]
                
                # Also extract individual answer fields if present
                for method in ["vector", "graph", "hybrid"]:
                    answer_key = f"{method}_answer"
                    if answer_key in payload:
                        current[method]["answer"] = payload[answer_key]

                # Extract context and prompts from generation node
                for method in ["vector", "graph", "hybrid"]:
                    context_key = f"{method}_context"
                    if context_key in payload:
                        context_data = payload[context_key]
                        if isinstance(context_data, list):
                            current[method]["context"] = context_data
                            # Extract sentences and chunks from context documents
                            ctx_sentences = []
                            ctx_chunks = []
                            for ctx_item in context_data:
                                if isinstance(ctx_item, dict):
                                    # Extract page_content as sentence
                                    page_content = ctx_item.get("page_content", "")
                                    if page_content and isinstance(page_content, str):
                                        ctx_sentences.append(page_content.strip())
                                    # Extract chunk_id or metadata as chunk identifier
                                    chunk_id = ctx_item.get("chunk_id") or ctx_item.get("id") or ctx_item.get("metadata", {}).get("chunk_id")
                                    if chunk_id:
                                        ctx_chunks.append(str(chunk_id))
                                elif isinstance(ctx_item, str):
                                    ctx_sentences.append(ctx_item.strip())
                            
                            if ctx_sentences:
                                current[method]["retrieved_context_sentences"] = _dedupe_preserve_order(ctx_sentences)
                            if ctx_chunks:
                                current[method]["retrieved_context_chunks"] = _dedupe_preserve_order(ctx_chunks)
                        else:
                            current[method]["context"] = []
                    
                    prompt_key = f"{method}_prompt"
                    if prompt_key in payload:
                        current[method]["prompt"] = payload[prompt_key]
                    
                    # Also check for direct context sentences/chunks fields
                    sentences_key = f"{method}_retrieved_context_sentences"
                    if sentences_key in payload:
                        current[method]["retrieved_context_sentences"] = payload[sentences_key] if isinstance(payload[sentences_key], list) else []
                    
                    chunks_key = f"{method}_retrieved_context_chunks"
                    if chunks_key in payload:
                        current[method]["retrieved_context_chunks"] = payload[chunks_key] if isinstance(payload[chunks_key], list) else []

                # Extract hallucination details (from check_hallucination node)
                if "hallucination_details" in payload or "hallucination_details_by_method" in payload:
                    # Extract hallucination data per method
                    hall_data = _extract_hallucination_data(payload)
                    for method in ["vector", "graph", "hybrid"]:
                        current[method].update(hall_data[method])
                
                # Extract RAGAS scores (from compute_ragas node - separate from hallucination)
                if "ragas_scores" in payload or "ragas_scores_by_method" in payload:
                    ragas_data = _extract_ragas_scores(payload)
                    for method in ["vector", "graph", "hybrid"]:
                        current[method].update(ragas_data[method])

                # Extract grading (from grade_answer node)
                if "grade_answer" in payload:
                    try:
                        ga = payload["grade_answer"]
                        if isinstance(ga, str):
                            ga = json.loads(ga)
                        if isinstance(ga, dict):
                            # Extract per-method grades from grade_by_method
                            if "grade_by_method" in ga:
                                grade_by_method = ga["grade_by_method"]
                                if isinstance(grade_by_method, dict):
                                    for method in ["vector", "graph", "hybrid"]:
                                        if method in grade_by_method:
                                            method_grade = grade_by_method[method]
                                            if isinstance(method_grade, dict):
                                                current[method]["grade_binary"] = method_grade.get("binary_score")
                                                current[method]["grade_missing_aspects"] = method_grade.get("missing_aspects", [])
                            
                            # Also store overall grade (backward compatibility)
                            current["binary_score"] = ga.get("binary_score")
                            current["missing_aspects"] = ga.get("missing_aspects", [])
                    except (json.JSONDecodeError, TypeError, KeyError) as e:
                        pass  # Continue if parsing fails
                
                # Extract per-method grading from top-level payload
                if "grade_by_method" in payload:
                    grade_by_method = payload["grade_by_method"]
                    if isinstance(grade_by_method, dict):
                        for method in ["vector", "graph", "hybrid"]:
                            if method in grade_by_method:
                                method_grade = grade_by_method[method]
                                if isinstance(method_grade, dict):
                                    current[method]["grade_binary"] = method_grade.get("binary_score")
                                    current[method]["grade_missing_aspects"] = method_grade.get("missing_aspects", [])
                
                # Also extract individual grade fields from top-level payload
                for method in ["vector", "graph", "hybrid"]:
                    grade_key = f"{method}_grade_binary"
                    if grade_key in payload:
                        current[method]["grade_binary"] = payload[grade_key]
                    missing_key = f"{method}_grade_missing_aspects"
                    if missing_key in payload:
                        current[method]["grade_missing_aspects"] = payload[missing_key]

    except asyncio.TimeoutError:
        current["status"] = "timeout"
        current["error_message"] = f"Request timeout after {REQUEST_TIMEOUT}s"
        generations.append(current)
    except Exception as e:
        current["status"] = "error"
        current["error_message"] = str(e)
        generations.append(current)

    if not generations:
        generations.append(current)

    generations[-1]["is_final_generation"] = True
    return generations


def _expand_to_long_format(
    generations: List[Dict[str, Any]],
    base_id: str,
    question_text: str,
) -> List[Dict[str, Any]]:
    """Expand generations to long format with one row per (generation, retrieval_method)."""
    rows = []

    for gen in generations:
        iteration = gen.get("generation_index", 0)
        
        for method in ["vector", "graph", "hybrid"]:
            method_data = gen.get(method, {})
            
            # Skip if no data for this method
            if not method_data or not method_data.get("answer"):
                continue
            
            row = {
                "Question": question_text,
                "BaseID": base_id,
                "Iteration": iteration,
                "retrieval": method,
                "is_final_generation": gen.get("is_final_generation", False),
                "trace_id": gen.get("trace_id"),
                "status": gen.get("status"),
            }
            
            # Add all method-specific data
            row.update(method_data)
            
            rows.append(row)

    return rows


def _expand_to_wide_format(
    generations: List[Dict[str, Any]],
    row_meta: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Expand generations to wide format with columns for each retrieval method."""
    rows = []
    
    for gen in generations:
        row = {**row_meta}
        
        # Add base fields
        for key in ["generation_index", "is_final_generation", "chat_id", "language", 
                    "trace_id", "status", "error_message", "binary_score", "missing_aspects"]:
            if key in gen:
                row[key] = gen[key]
        
        # Add method-specific columns with prefixes
        for method in ["vector", "graph", "hybrid"]:
            method_data = gen.get(method, {})
            for key, value in method_data.items():
                col_name = f"{method}_{key}"
                row[col_name] = value
        
        rows.append(row)
    
    return rows


async def process_question_batch(
    client: httpx.AsyncClient,
    questions: List[Dict[str, Any]],
    language: str,
    checkpoint: EvaluationCheckpoint,
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Process a batch of questions sequentially."""
    
    all_wide_rows = []
    all_long_rows = []
    
    for question_data in questions:
        question_text = question_data['question_text']
        chat_id = question_data['chat_id']
        base_id = question_data['base_id']
        row_meta = question_data['row_meta']
        
        if checkpoint.is_completed(chat_id):
            continue
        
        try:
            gen_metrics_list = await run_single_question(
                client=client,
                question=question_text,
                language=language,
                chat_id=chat_id,
            )
            
            # Wide format
            wide_rows = _expand_to_wide_format(gen_metrics_list, row_meta)
            
            # Long format
            long_rows = _expand_to_long_format(
                gen_metrics_list,
                base_id=base_id,
                question_text=question_text,
            )
            
            checkpoint.mark_completed(chat_id)
            
            all_wide_rows.extend(wide_rows)
            all_long_rows.extend(long_rows)
            
        except Exception as e:
            print(f"\n❌ Error processing question {chat_id}: {e}")
            continue
    
    return all_wide_rows, all_long_rows


async def evaluate_questions(
    path_to_excel: str = EXCEL_PATH,
    language: str = "de",
    chat_id_prefix: str = "eval",
    max_concurrent: int = MAX_CONCURRENT_REQUESTS,
    resume: bool = True,
    incremental_save: bool = True,
    save_every_n_batches: int = 5,
) -> pd.DataFrame:
    """Evaluate questions with batched concurrent processing."""
    # Try reading with default header (row 0), if that doesn't work, try row 1
    try:
        df_questions = pd.read_excel(path_to_excel)
        if "Frage" not in df_questions.columns:
            # Try reading with header in row 1 (skip first row)
            df_questions = pd.read_excel(path_to_excel, header=1)
    except Exception:
        # If default fails, try with header=1
        df_questions = pd.read_excel(path_to_excel, header=1)

    if "Frage" not in df_questions.columns:
        # Try to find the question column by alternative names
        possible_question_cols = ["Frage", "Question", "question", "frage", "Column2"]
        for col_name in possible_question_cols:
            if col_name in df_questions.columns:
                df_questions = df_questions.rename(columns={col_name: "Frage"})
                break
        
        if "Frage" not in df_questions.columns:
            raise ValueError(
                f"Excel file must contain a 'Frage' column. "
                f"Found columns: {list(df_questions.columns)}"
            )

    checkpoint = EvaluationCheckpoint()
    if not resume:
        checkpoint.clear()

    all_questions = []
    for idx, (i, row) in enumerate(df_questions.iterrows()):
        question_text = str(row["Frage"])
        
        if "ID" in row and not pd.isna(row["ID"]):
            chat_id = str(row["ID"])
        else:
            chat_id = f"{chat_id_prefix}-{idx}"
        
        if "BaseID" in row and not pd.isna(row["BaseID"]):
            base_id = str(row["BaseID"])
        else:
            base_id = f"Q{idx + 1}"
        
        all_questions.append({
            'question_text': question_text,
            'chat_id': chat_id,
            'base_id': base_id,
            'row_meta': row.to_dict(),
        })
    
    questions_to_process = [
        q for q in all_questions 
        if not checkpoint.is_completed(q['chat_id'])
    ]
    
    if resume and len(questions_to_process) < len(all_questions):
        completed_count = len(all_questions) - len(questions_to_process)
        print(f"📋 Resuming: {completed_count} questions already completed, {len(questions_to_process)} remaining")
    
    # Process all questions sequentially (one at a time)
    batches = [[q] for q in questions_to_process]
    
    wide_rows: List[Dict[str, Any]] = []
    long_rows: List[Dict[str, Any]] = []
    
    if resume and incremental_save:
        if Path(CSV_OUT_WIDE).exists():
            existing_wide = pd.read_csv(CSV_OUT_WIDE)
            wide_rows = existing_wide.to_dict('records')
            print(f"📂 Loaded {len(wide_rows)} existing wide rows")
        
        if Path(CSV_OUT_LONG).exists():
            existing_long = pd.read_csv(CSV_OUT_LONG)
            long_rows = existing_long.to_dict('records')
            print(f"📂 Loaded {len(long_rows)} existing long rows")
    
    timeout_config = httpx.Timeout(REQUEST_TIMEOUT, connect=30.0)
    
    async with httpx.AsyncClient(timeout=timeout_config) as client:
        with tqdm_asyncio(total=len(questions_to_process), desc="Evaluating questions") as pbar:
            for batch_idx, batch in enumerate(batches):
                batch_wide, batch_long = await process_question_batch(
                    client, batch, language, checkpoint
                )
                
                wide_rows.extend(batch_wide)
                long_rows.extend(batch_long)
                
                pbar.update(len(batch))
                
                if incremental_save and (batch_idx + 1) % save_every_n_batches == 0:
                    _save_dataframes(wide_rows, long_rows)
                    print(f"\n💾 Incremental save: {len(wide_rows)} wide rows, {len(long_rows)} long rows")
    
    df_wide, df_long = _save_dataframes(wide_rows, long_rows)
    
    print("\n✅ --- Evaluation Complete ---")
    print(f"Wide metrics: {CSV_OUT_WIDE} / {PARQUET_OUT_WIDE}")
    print(f"Long view:    {CSV_OUT_LONG} / {PARQUET_OUT_LONG}")
    print(f"Total questions processed: {len(questions_to_process)}")
    print(f"Total wide rows: {len(wide_rows)}")
    print(f"Total long rows: {len(long_rows)}")
    
    if not df_wide.empty:
        print("\nWide format method columns:")
        method_cols = [col for col in df_wide.columns if any(col.startswith(f"{m}_") for m in ["vector", "graph", "hybrid"])]
        print(f"  {len(method_cols)} columns across all methods")
    
    if not df_long.empty:
        print("\nLong format sample:")
        print(df_long.head())
        print(f"\nRetrieval methods: {df_long['retrieval'].unique().tolist()}")
    
    return df_long


def _serialize_lists_for_parquet(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert list and dict columns to JSON strings for Parquet compatibility.
    PyArrow cannot directly serialize Python list/dict objects.
    
    This function identifies columns containing lists or dicts and converts them
    to JSON strings, which PyArrow can handle.
    """
    df = df.copy()
    
    # Known columns that commonly contain lists
    known_list_columns = [
        'missing_aspects',
        'context',
        'statement_details',
        'retrieved_context_sentences',
        'retrieved_context_chunks',
    ]
    
    for col in df.columns:
        # Explicitly handle known list columns
        if col in known_list_columns or any(col.endswith(f"_{k}") for k in known_list_columns):
            df[col] = df[col].apply(
                lambda x: (
                    json.dumps(x, ensure_ascii=False) 
                    if isinstance(x, (list, dict)) and x is not None 
                    else x
                )
            )
            continue
        
        # For other object-type columns, check if they contain lists/dicts
        if df[col].dtype == 'object':
            try:
                # Check if column contains any lists or dicts
                non_null = df[col].dropna()
                if not non_null.empty:
                    # Sample check: look at first 50 non-null values
                    sample_size = min(50, len(non_null))
                    sample_values = non_null.head(sample_size)
                    has_lists_or_dicts = any(
                        isinstance(v, (list, dict)) and v is not None 
                        for v in sample_values
                    )
                    
                    if has_lists_or_dicts:
                        # Convert all list/dict values to JSON strings
                        df[col] = df[col].apply(
                            lambda x: (
                                json.dumps(x, ensure_ascii=False) 
                                if isinstance(x, (list, dict)) and x is not None 
                                else x
                            )
                        )
            except Exception as e:
                # If checking fails, try to serialize anyway (defensive)
                print(f"Warning: Error checking column '{col}' for lists/dicts: {e}. Attempting serialization anyway.")
                try:
                    df[col] = df[col].apply(
                        lambda x: (
                            json.dumps(x, ensure_ascii=False) 
                            if isinstance(x, (list, dict)) and x is not None 
                            else x
                        )
                    )
                except Exception as e2:
                    print(f"Warning: Failed to serialize column '{col}': {e2}. Leaving as-is.")
    
    return df


def _save_dataframes(wide_rows: List[Dict], long_rows: List[Dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Save dataframes to disk."""
    df_wide = pd.DataFrame(wide_rows)
    df_long = pd.DataFrame(long_rows)
    
    expected_ragas_metrics = ["faithfulness", "answer_relevancy"]
    
    if not df_wide.empty:
        # Ensure all method-specific columns exist
        for method in ["vector", "graph", "hybrid"]:
            # Answers
            if f"{method}_answer" not in df_wide.columns:
                df_wide[f"{method}_answer"] = None
            
            # RAGAS scores
            for metric in expected_ragas_metrics:
                col = f"{method}_ragas_{metric}"
                if col not in df_wide.columns:
                    df_wide[col] = None
            
            # Context
            if f"{method}_retrieved_context_sentences" not in df_wide.columns:
                df_wide[f"{method}_retrieved_context_sentences"] = None
            if f"{method}_retrieved_context_chunks" not in df_wide.columns:
                df_wide[f"{method}_retrieved_context_chunks"] = None
            
            # Hallucination metrics
            if f"{method}_hallucination_binary_score" not in df_wide.columns:
                df_wide[f"{method}_hallucination_binary_score"] = None
        
        # Order columns logically
        excel_cols = [c for c in ["ID", "Frage", "BaseID", "Suchstrategie", "Dokument"] 
                      if c in df_wide.columns]
        gen_cols = [c for c in ["generation_index", "is_final_generation", "chat_id", 
                                "language", "trace_id", "status", "error_message",
                                "binary_score", "missing_aspects"]
                    if c in df_wide.columns]
        
        # Group method-specific columns
        method_cols = []
        for method in ["vector", "graph", "hybrid"]:
            method_cols.extend([c for c in df_wide.columns if c.startswith(f"{method}_")])
        
        remaining_cols = [c for c in df_wide.columns 
                         if c not in excel_cols + gen_cols + method_cols]
        
        df_wide = df_wide[excel_cols + gen_cols + method_cols + remaining_cols]
        
        # Serialize lists for Parquet compatibility
        df_wide_parquet = _serialize_lists_for_parquet(df_wide)
        
        df_wide.to_csv(CSV_OUT_WIDE, index=False)
        df_wide_parquet.to_parquet(PARQUET_OUT_WIDE, index=False)
    
    if not df_long.empty:
        # Ensure RAGAS columns exist
        for metric in expected_ragas_metrics:
            col = f"ragas_{metric}"
            if col not in df_long.columns:
                df_long[col] = None
        
        # Ensure context columns exist
        if "retrieved_context_sentences" not in df_long.columns:
            df_long["retrieved_context_sentences"] = None
        if "retrieved_context_chunks" not in df_long.columns:
            df_long["retrieved_context_chunks"] = None
        
        # Order columns logically
        priority_cols = ["Question", "BaseID", "Iteration", "retrieval", "answer"]
        ragas_cols = [f"ragas_{m}" for m in expected_ragas_metrics if f"ragas_{m}" in df_long.columns]
        context_cols = ["retrieved_context_sentences", "retrieved_context_chunks"]
        hall_cols = [c for c in df_long.columns if c.startswith("hallucination_")]
        remaining_cols = [c for c in df_long.columns 
                         if c not in priority_cols + ragas_cols + context_cols + hall_cols]
        
        df_long = df_long[priority_cols + ragas_cols + context_cols + hall_cols + remaining_cols]
        
        # Serialize lists for Parquet compatibility
        df_long_parquet = _serialize_lists_for_parquet(df_long)
        
        df_long.to_csv(CSV_OUT_LONG, index=False)
        df_long_parquet.to_parquet(PARQUET_OUT_LONG, index=False)
    
    return df_wide, df_long


if __name__ == "__main__":
    asyncio.run(evaluate_questions(
        max_concurrent=5,
        resume=True,
        incremental_save=True,
        save_every_n_batches=1
    ))
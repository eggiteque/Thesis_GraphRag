"""
Datenaufbereitung und Ingestion für das GraphRAG-System.

Dieses Modul verwaltet die Verarbeitung von PDF-Dokumenten, Entity-Extraktion,
Chunk-Erstellung und die Speicherung in Neo4j.
"""
import os
import re
import json
import asyncio
import logging
import hashlib
import uuid
import time
import io
import base64
import zlib
from collections import defaultdict
from typing import List, Dict, Any, Optional, Tuple

from langchain.schema import Document
from unstructured.partition.auto import partition
from unstructured.chunking.title import chunk_by_title
from unstructured.staging.base import elements_to_json

from neo4j_graphrag.experimental.components.entity_relation_extractor import (
    LLMEntityRelationExtractor,
)
from neo4j_graphrag.experimental.components.types import (
    Neo4jGraph,
    Neo4jNode,
    Neo4jRelationship,
    LexicalGraphConfig,
)
from neo4j_graphrag.llm import LLMInterface
import neo4j

from services.KnowledgeGraph.graph_sync import (
    sync_entities_and_chunks,
    sync_relationships,
)
from services.KnowledgeGraph.triples import (
    enrich_entities_with_detailed_models,
)
from services.KnowledgeGraph.utils import (
    validate_chunk_id_mapping,
    extract_relationships_from_entities,
    parse_raw_objects_to_entities,
)
from services.common import ImageDescription, ExtractedEntity, ExtractedRelation

from config.init_things import (
    get_neo4j_vector,
    get_img_vectorstore,
    get_neo4j_graph,
    get_llm,
)

log = logging.getLogger("setup_data")


def convert_neo4j_graph_to_extracted_entities(
    graph: Neo4jGraph,
    chunk_id: str,
    chunk_metadata: Dict[str, Any],
) -> List[ExtractedEntity]:
    """
    Konvertiert neo4j-graphrag Neo4jGraph-Ausgabe in ExtractedEntity-Format.
    
    Args:
        graph: Der Neo4jGraph aus neo4j-graphrag-Extraktion.
        chunk_id: Die Chunk-ID, aus der dieser Graph extrahiert wurde.
        chunk_metadata: Metadaten für den Chunk.
        
    Returns:
        List[ExtractedEntity]: Liste von ExtractedEntity-Objekten, kompatibel mit dem bestehenden System.
    """
    entities = []
    entity_map = {}
    
    lexical_labels = {"Document", "Chunk"}
    
    for node in graph.nodes:
        if node.label in lexical_labels:
            continue
            
        # Extract entity name from node properties
        entity_name = None
        if hasattr(node, "properties") and node.properties:
            entity_name = (
                node.properties.get("name") or
                node.properties.get("entity_name") or
                node.properties.get("title") or
                node.id
            )
        else:
            entity_name = node.id
            
        if not entity_name:
            continue
            
        entity_map[node.id] = entity_name
        
        label = node.label or "Entity"
        
        properties = {}
        if hasattr(node, "properties") and node.properties:
            properties = {k: v for k, v in node.properties.items() 
                         if k not in ["name", "entity_name", "title"]}
        
        properties["chunk_id"] = chunk_id
        properties["label"] = label
        properties["source_file"] = chunk_metadata.get("source_file", "unknown_file")
        
        entity = ExtractedEntity(
            entity_name=str(entity_name),
            label=label,
            chunk_id=chunk_id,
            properties=properties,
            relations=[],
        )
        entities.append(entity)
    
    for rel in graph.relationships:
        start_name = entity_map.get(rel.start_node_id)
        end_name = entity_map.get(rel.end_node_id)
        
        if not start_name or not end_name:
            continue
            
        for entity in entities:
            if entity.entity_name == start_name:
                rel_properties = {}
                if hasattr(rel, "properties") and rel.properties:
                    rel_properties = rel.properties.copy()
                rel_properties["chunk_id"] = chunk_id
                
                relation = ExtractedRelation(
                    chunk_id=chunk_id,
                    entity=str(end_name),
                    relation=rel.type or "RELATED_TO",
                    properties=rel_properties,
                )
                entity.relations.append(relation)
                break
    
    return entities

def get_content_hash(text: str) -> str:
    """
    Berechnet einen stabilen Content-Hash für einen Chunk-Text.

    Args:
        text: Der zu hashende Text.

    Returns:
        str: MD5-Hash des Texts.
    """
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def is_chunk_already_processed(chunk_id: str, content_hash: str) -> bool:
    """
    Prüft, ob der gegebene Chunk in Neo4j mit demselben Content-Hash existiert.

    Args:
        chunk_id: Die Chunk-ID.
        content_hash: Der Content-Hash.

    Returns:
        bool: True wenn Chunk bereits verarbeitet wurde, sonst False.
    """
    graph = get_neo4j_graph()
    result = graph.query(
        """
        MATCH (c:Chunk {id: $chunk_id})
        RETURN c.content_hash AS existing_hash
        """,
        {"chunk_id": chunk_id},
    )
    return bool(result) and result[0].get("existing_hash") == content_hash


def was_checked_for_entities(chunk_id: str) -> bool:
    """
    Prüft, ob ein Chunk bereits für Entity-Extraktion verarbeitet wurde.

    Args:
        chunk_id: Die Chunk-ID.

    Returns:
        bool: True wenn bereits geprüft, sonst False.
    """
    graph = get_neo4j_graph()
    result = graph.query(
        """
        MATCH (c:Chunk {id: $chunk_id})
        RETURN coalesce(c.entity_checked, false) AS checked
        """,
        {"chunk_id": chunk_id},
    )
    return bool(result) and bool(result[0].get("checked", False))


def batch_chunks(chunks: List[Any], batch_size: int):
    """
    Gibt eine Liste von Elementen in festen Batch-Größen zurück.

    Args:
        chunks: Die Liste von Chunks.
        batch_size: Die Batch-Größe.

    Yields:
        List[Any]: Batches von Chunks.
    """
    for i in range(0, len(chunks), batch_size):
        yield chunks[i : i + batch_size]


def normalize_string(value: str) -> str:
    """
    Normalisiert möglicherweise in Anführungszeichen gesetzte/unregelmäßige Strings (für Bildobjektnamen).

    Args:
        value: Der zu normalisierende String.

    Returns:
        str: Normalisierter String.
    """
    if not isinstance(value, str):
        return value
    value = value.strip().strip('"').strip("'")
    value = re.sub(r"\s+", " ", value)
    value = value.replace("„", "").replace("“", "").replace("”", "").strip()
    return value


class OllamaLLMAdapter(LLMInterface):
    """
    Adapter, um OllamaClient mit neo4j-graphrag's LLMInterface kompatibel zu machen.
    """
    
    def __init__(self, ollama_client):
        """
        Initialisiert den OllamaLLMAdapter.

        Args:
            ollama_client: Der OllamaClient.
        """
        self.ollama_client = ollama_client
    
    async def invoke(self, prompt: str, **kwargs) -> str:
        """
        Ruft das LLM mit einem Prompt auf.

        Args:
            prompt: Der Prompt.
            **kwargs: Zusätzliche Argumente.

        Returns:
            str: Die LLM-Antwort.
        """
        return await self.ollama_client.generate(prompt)
    
    async def astream(self, prompt: str, **kwargs):
        """
        Streamt Antworten vom LLM.

        Args:
            prompt: Der Prompt.
            **kwargs: Zusätzliche Argumente.

        Yields:
            str: Stream-Chunks der Antwort.
        """
        response = await self.ollama_client.generate(prompt, stream=True)
        yield response


def get_pdf_documents(filenames: Optional[List[str]] = None) -> List[Document]:
    """
    Lädt und parst PDFs, die in Neo4j als Base64-Strings gespeichert sind, in Documents.

    - Verwendet unstructured-Bibliothek direkt zum Parsen von PDFs
    - Extrahiert Bilder und bewahrt originale Elemente für nachgelagerte Bildanalyse
    - Setzt source_file, page/page_number und page_count Metadaten.

    Args:
        filenames: Optionale Liste von Dateinamen zum Laden.

    Returns:
        List[Document]: Liste von Document-Objekten.
    """
    start_time = time.time()
    log.info(">>> get_pdf_documents started")
    docs: List[Document] = []
    graph = get_neo4j_graph()

    log.info("Fetching PDF files from Neo4j")
    query = (
        """
        MATCH (d:Document)
        WHERE d.name IN $filenames
        RETURN d.name AS name, d.pdf_base64 AS pdf_data
        """
    )
    documents = graph.query(query, {"filenames": filenames})

    for doc in documents:
        filename = doc["name"]
        base64_pdf = doc.get("pdf_data")
        if not base64_pdf:
            log.warning(f"Document {filename} has no stored PDF data")
            continue
        try:
            pdf_bytes = base64.b64decode(base64_pdf.split(",")[-1])
            buffer = io.BytesIO(pdf_bytes)
            log.info(f"Loading file: {filename} from memory using unstructured")
            
            elements = partition(
                file=buffer,
                strategy="hi_res",
                infer_table_structure=True,
                extract_image_block_types=["Image"],
                extract_image_block_to_payload=True,
            )
            
            chunks = chunk_by_title(
                elements=elements,
                max_characters=1000,
                combine_text_under_n_chars=0,
            )
            
            page_nums = []
            loaded_docs = []
            orig_elements_data = elements_to_json(elements)
            orig_elements_compressed = base64.b64encode(
                zlib.compress(orig_elements_data.encode("utf-8"))
            ).decode("utf-8")
            
            for chunk in chunks:
                page_num = chunk.metadata.get("page_number") or chunk.metadata.get("page")
                if isinstance(page_num, int):
                    page_nums.append(page_num)
                
                doc_chunk = Document(
                    page_content=chunk.text,
                    metadata={
                        **chunk.metadata,
                        "source_file": filename,
                        "orig_elements": orig_elements_compressed,
                    }
                )
                loaded_docs.append(doc_chunk)
            
            page_count = max(page_nums) if page_nums else None
            
            for doc_chunk in loaded_docs:
                md = doc_chunk.metadata
                md["source_file"] = filename
                if page_count is not None:
                    md["page_count"] = page_count
                if "page_number" in md:
                    md["page"] = md["page_number"]

            docs.extend(loaded_docs)
            log.info(f"Successfully loaded {page_count} pages from '{filename}'")
        except Exception:
            log.exception(f"Failed to load {filename}")

    log.info(f"Total loaded documents from all files: {len(docs)}")
    log.info("<<< get_pdf_documents completed in {:.2f}s".format(time.time() - start_time))
    return docs


async def aget_pdf_documents(filenames: Optional[List[str]] = None) -> List[Document]:
    """
    Asynchroner Wrapper für get_pdf_documents (für Aufrufer, die await bevorzugen).

    Args:
        filenames: Optionale Liste von Dateinamen zum Laden.

    Returns:
        List[Document]: Liste von Document-Objekten.
    """
    return await asyncio.to_thread(get_pdf_documents, filenames)



def store_chunks_in_neo4j(chunks: List[Document]):
    """
    Führt Upsert von Dokumenten & Chunks in Neo4j durch und pusht Embeddings zum Vector-Store.

    Args:
        chunks: Liste von Document-Objekten zum Speichern.
    """
    start_time = time.time()
    log.info(">>> store_chunks_in_neo4j started")

    log.info(f"Storing {len(chunks)} chunks into Neo4j vector index...")
    graph = get_neo4j_graph()
    vector_store = get_neo4j_vector()

    file_to_chunks: Dict[str, List[Document]] = {}
    for chunk in chunks:
        chunk_id = chunk.metadata.get("chunk_id")
        content_hash = chunk.metadata.get("content_hash")
        if is_chunk_already_processed(chunk_id, content_hash):
            log.info(f"Skipping chunk already stored with same content: {chunk_id}")
            continue
        source_file = chunk.metadata.get("source_file", "unknown_file")
        file_to_chunks.setdefault(source_file, []).append(chunk)

    for source_file, grouped_chunks in file_to_chunks.items():
        if not grouped_chunks:
            continue
        first_chunk = grouped_chunks[0]
        doc_meta = first_chunk.metadata if isinstance(first_chunk.metadata, dict) else {}
        title = doc_meta.get("title") or source_file
        total_chunks = len(grouped_chunks)
        page_count = doc_meta.get("page_count")
        try:
            graph.query(
                """
                MERGE (d:Document {name: $source_file})
                SET d.title = $title,
                    d.page_count = $page_count,
                    d.total_chunks = $total_chunks,
                    d.ingested_at = timestamp()
                """,
                {
                    "source_file": source_file,
                    "title": title,
                    "page_count": page_count,
                    "total_chunks": total_chunks,
                },
            )
            log.info(
                f"Upserted Document '{source_file}' ({len(grouped_chunks)} new chunks)."
            )
        except Exception as e:
            log.error(f"Failed to upsert Document {source_file}: {e}")

        try:
            vector_store.add_documents(grouped_chunks)
            log.info(
                f"Added {len(grouped_chunks)} new chunks to vector store with embeddings."
            )
        except Exception:
            log.exception("Failed to store chunks in vector index.")
            continue

        for chunk in grouped_chunks:
            chunk_id = chunk.metadata["chunk_id"]
            try:
                graph.query(
                    """
                    MERGE (c:Chunk {id: $chunk_id})
                    ON CREATE SET c.name = $chunk_id
                    SET c.source_file = $source_file,
                        c.text = $text,
                        c.content_hash = $content_hash,
                        c.entity_checked = false
                    WITH c
                    MATCH (d:Document {name: $source_file})
                    MERGE (d)-[:HAS_CHUNK]->(c)
                    """,
                    {
                        "chunk_id": chunk_id,
                        "source_file": source_file,
                        "text": chunk.page_content,
                        "content_hash": chunk.metadata.get("content_hash", ""),
                    },
                )
                log.debug(
                    f"Updated chunk {chunk_id} and linked to Document {source_file}"
                )
            except Exception as e:
                log.error(
                    f"Failed to update chunk {chunk_id} and link to document: {e}"
                )
    log.info("<<< store_chunks_in_neo4j completed in {:.2f}s".format(time.time() - start_time))


def store_and_index_image_descriptions(
    chunk_id: str,
    image_analysis: dict,
    filename: str,
    mentioned_in_chunks: list[str] | None = None,
):
    """
    Persistiert Bildobjekt-Beschreibungen in einem Bild-Vector-Store und verknüpft sie mit Neo4j.

    Args:
        chunk_id: Die Chunk-ID.
        image_analysis: Dictionary mit Bildanalyse-Ergebnissen.
        filename: Der Dateiname.
        mentioned_in_chunks: Optionale Liste von Chunk-IDs, in denen das Bild erwähnt wird.
    """
    graph = get_neo4j_graph()
    io_store = get_img_vectorstore()

    graph.query(
        """
      MERGE (d:Document {name: $filename})
      MERGE (c:Chunk {id: $chunk_id})
      MERGE (d)-[:HAS_CHUNK]->(c)
    """,
        {"chunk_id": chunk_id, "filename": filename},
    )

    texts: List[str] = []
    metadatas: List[Dict[str, Any]] = []
    ids: List[str] = []

    for obj in image_analysis.get("objects", []):
        name = normalize_string(obj.get("name", "Unknown"))
        attributes = obj.get("attributes", "")
        confidence = float(obj.get("confidence", 0.0))

        description = f"{name} ({confidence:.2f}): {attributes}"
        object_id = f"{chunk_id}::{name}"

        texts.append(description)
        metadatas.append(
            {
                "chunk_id": chunk_id,
                "object_name": name,
                "source_file": filename,
                "attributes": attributes,
                "confidence": confidence,
                "image_summary": image_analysis.get("summary", ""),
                "image_scene": image_analysis.get("scene", ""),
                "image_colors": image_analysis.get("colors", []),
                "image_time_of_day": image_analysis.get("time_of_day", "Unknown"),
                "image_setting": image_analysis.get("setting", "Unknown"),
                "image_text_content": image_analysis.get("text_content", ""),
            }
        )
        ids.append(object_id)

    if texts:
        io_store.add_texts(texts=texts, metadatas=metadatas, ids=ids)
        graph.query(
            """
          UNWIND $pairs AS row
          MATCH (c:Chunk {id: row.chunk_id})
          MATCH (io:ImageObject {id: row.id})   // id set via add_texts(ids=...)
          MERGE (io)-[:MENTIONED_IN]->(c)
        """,
            {"pairs": [{"chunk_id": chunk_id, "id": i} for i in ids]},
        )

        if mentioned_in_chunks:
            graph.query(
                """
              UNWIND $rows AS row
              MATCH (io:ImageObject {id: row.id})
              MATCH (ctx:Chunk {id: row.ctx})
              MERGE (io)-[:MENTIONED_IN]->(ctx)
            """,
                {
                    "rows": [
                        {"id": i, "ctx": ctx}
                        for i in ids
                        for ctx in mentioned_in_chunks
                        if ctx != chunk_id
                    ]
                },
            )

CANCEL_FLAGS: dict[str, asyncio.Event] = {}

async def embed_only(filename: str | None = None, progress_callback=None):
    """
    Berechnet und persistiert nur Embeddings + Chunk-Knoten; keine Entity/Bild-Arbeit.

    Args:
        filename: Optionaler Dateiname zum Verarbeiten.
        progress_callback: Optionaler Callback für Fortschritts-Updates.

    Yields:
        Dict[str, Any]: Fortschritts-Updates.
    """
    ingest_id = str(uuid.uuid4())[:8]
    log.info(f"[{ingest_id}] >>> embed_only started for {filename or 'ALL'}")

    raw_docs = await asyncio.to_thread(get_pdf_documents, [filename] if filename else None)
    if not raw_docs:
        log.warning(f"[{ingest_id}] No PDF documents found.")
        return

    filtered_chunks: List[Document] = []
    for i, chunk in enumerate(raw_docs):
        source_file = chunk.metadata.get("source_file", "unknown_file")
        chunk_id = f"{source_file}_chunk_{i}"
        content_hash = get_content_hash(chunk.page_content)
        chunk.metadata.update(
            {
                "id": chunk_id,
                "chunk_id": chunk_id,
                "source_file": source_file,
                "content_hash": content_hash,
                "text": chunk.page_content,
            }
        )
        if is_chunk_already_processed(chunk_id, content_hash):
            log.info(f"[{ingest_id}] Skipping unchanged chunk: {chunk_id}")
            continue
        filtered_chunks.append(chunk)

    if not filtered_chunks:
        log.info(f"[{ingest_id}] Nothing to embed.")
        if progress_callback:
            yield {"status": "complete", "progress": 0.0, "filename": filename}
        return

    store_chunks_in_neo4j(filtered_chunks)
    log.info(
        f"[{ingest_id}] Stored {len(filtered_chunks)} chunks to vector store + Neo4j (no entities/images)."
    )
    if progress_callback:
        yield {"status": "embedded", "progress": 0.0, "filename": filename}


async def extract_entities_only(filename: str, progress_callback=None):
    """
    Führt NUR die Entity/Relationship-Pipeline über noch nicht geprüfte Chunks mit neo4j-graphrag aus.

    Args:
        filename: Der Dateiname zum Verarbeiten.
        progress_callback: Optionaler Callback für Fortschritts-Updates.

    Yields:
        Dict[str, Any]: Fortschritts-Updates.
    """
    _llm = get_llm()
    ingest_id = str(uuid.uuid4())[:8]
    start_time = time.time()
    log.info(f"[{ingest_id}] >>> extract_entities_only started for {filename}")

    raw_docs = await asyncio.to_thread(get_pdf_documents, [filename])
    if not raw_docs:
        log.warning(f"[{ingest_id}] No chunks found for {filename}")
        if progress_callback:
            yield {"status": "complete", "progress": 1.0, "filename": filename}
        return

    chunks: List[Document] = []
    for i, chunk in enumerate(raw_docs):
        source_file = chunk.metadata.get("source_file", filename)
        chunk_id = f"{source_file}_chunk_{i}"
        content_hash = get_content_hash(chunk.page_content)
        chunk.metadata.update(
            {
                "id": chunk_id,
                "chunk_id": chunk_id,
                "source_file": source_file,
                "content_hash": content_hash,
                "text": chunk.page_content,
            }
        )
        if was_checked_for_entities(chunk_id):
            continue
        chunks.append(chunk)

    if not chunks:
        log.info(
            f"[{ingest_id}] All chunks already have entity_checked=true for {filename}"
        )
        if progress_callback:
            yield {"status": "complete", "progress": 1.0, "filename": filename}
        return

    BATCH_SIZE = 5
    total = len(chunks)
    completed = 0

    cancel_event = CANCEL_FLAGS.setdefault(filename, asyncio.Event())
    cancel_event.clear()

    llm_adapter = OllamaLLMAdapter(_llm)
    extractor = LLMEntityRelationExtractor(llm=llm_adapter)

    for batch in batch_chunks(chunks, BATCH_SIZE):
        if cancel_event.is_set():
            log.info(f"[{ingest_id}] Cancellation requested for {filename} (pre-LLM)")
            if progress_callback:
                yield {
                    "status": "stopped",
                    "progress": round(completed / total, 3),
                    "filename": filename,
                }
            return
        try:
            chunk_metadata_map: Dict[str, Dict[str, Any]] = {}
            all_entities: List[ExtractedEntity] = []
            
            for chunk in batch:
                cid = chunk.metadata["chunk_id"]
                chunk_metadata_map[cid] = chunk.metadata
                
                if cancel_event.is_set():
                    break
                
                try:
                    graph = await extractor.run(chunk.page_content)
                    
                    extracted = convert_neo4j_graph_to_extracted_entities(
                        graph, cid, chunk.metadata
                    )
                    all_entities.extend(extracted)
                except Exception as e:
                    log.error(f"[{ingest_id}] Error extracting from chunk {cid}: {e}")
                    continue

            if cancel_event.is_set():
                if progress_callback:
                    yield {
                        "status": "stopped",
                        "progress": round(completed / total, 3),
                        "filename": filename,
                    }
                return

            entities = validate_chunk_id_mapping(
                all_entities, list(chunk_metadata_map.keys())
            )
            relationships = extract_relationships_from_entities(entities)
            sync_relationships(relationships)

            if cancel_event.is_set():
                if progress_callback:
                    yield {
                        "status": "stopped",
                        "progress": round(completed / total, 3),
                        "filename": filename,
                    }
                return

            entities = await enrich_entities_with_detailed_models(
                entities, chunk_metadata_map
            )

            if cancel_event.is_set():
                if progress_callback:
                    yield {
                        "status": "stopped",
                        "progress": round(completed / total, 3),
                        "filename": filename,
                    }
                return

            sync_entities_and_chunks(entities, list(chunk_metadata_map.keys()))

            graph = get_neo4j_graph()
            for chunk in batch:
                cid = chunk.metadata["chunk_id"]
                graph.query(
                    "MATCH (c:Chunk {id: $cid}) SET c.entity_checked = true", {"cid": cid}
                )

            completed += len(batch)
            if progress_callback:
                yield {
                    "status": "processing",
                    "processed_chunks": len(batch),
                    "progress": round(completed / total, 3),
                    "filename": filename,
                }
        except Exception as e:
            log.exception(f"[{ingest_id}] Error extracting entities for {filename}: {e}")
            if progress_callback:
                yield {"status": "error", "message": str(e)}
            return

    if progress_callback:
        yield {"status": "complete", "progress": 1.0, "filename": filename}
    log.info(
        f"[{ingest_id}] <<< extract_entities_only completed in {time.time() - start_time:.2f}s"
    )


def request_cancel(filename: str):
    """
    Fordert Abbruch der Verarbeitung für eine Datei an.

    Args:
        filename: Der Dateiname, für den der Abbruch angefordert wird.
    """
    ev = CANCEL_FLAGS.setdefault(filename, asyncio.Event())
    ev.set()


async def ingest(filename: Optional[str] = None, progress_callback=None):
    """
    Vereinheitlichte Ingestion-Pipeline: Chunks + Entity-Graph + Bildanalyse.

    Args:
        filename: Optionaler Dateiname zum Verarbeiten.
        progress_callback: Optionaler Callback für Fortschritts-Updates.

    Yields:
        Dict[str, Any]: Fortschritts-Updates.
    """
    _llm = get_llm()
    ingest_id = str(uuid.uuid4())[:8]
    start_time = time.time()
    log.info(f"[{ingest_id}] >>> ingest started")

    log.info(
        f"[{ingest_id}] Starting ingestion process for {'all PDFs' if not filename else filename}..."
    )

    raw_docs = await asyncio.to_thread(get_pdf_documents, [filename] if filename else None)
    if not raw_docs:
        log.warning(f"[{ingest_id}] No PDF documents found.")
        return

    log.info(f"[{ingest_id}] {len(raw_docs)} documents selected for processing.")

    filtered_chunks: List[Document] = []
    for i, chunk in enumerate(raw_docs):
        source_file = chunk.metadata.get("source_file", "unknown_file")
        chunk_id = f"{source_file}_chunk_{i}"
        content_hash = get_content_hash(chunk.page_content)
        chunk.metadata.update(
            {
                "id": chunk_id,
                "chunk_id": chunk_id,
                "source_file": source_file,
                "content_hash": content_hash,
                "text": chunk.page_content,
            }
        )
        chunk_exists = is_chunk_already_processed(chunk_id, content_hash)
        already_checked = was_checked_for_entities(chunk_id)
        if chunk_exists and already_checked:
            log.info(
                f"[{ingest_id}] Skipping unchanged + already-processed chunk: {chunk_id}"
            )
            continue
        filtered_chunks.append(chunk)

    if not filtered_chunks:
        log.warning(f"[{ingest_id}] No new or changed chunks to process.")
        return

    total_chunks = len(filtered_chunks)
    completed_chunks = 0

    store_chunks_in_neo4j(filtered_chunks)
    log.info(f"[{ingest_id}] Stored chunks to vector store and Neo4j.")
    if progress_callback:
        yield {"status": "chunk_ingested"}

    chunk_index_map: Dict[tuple[str, int], str] = {}
    for idx, chunk in enumerate(filtered_chunks):
        source_file = chunk.metadata["source_file"]
        chunk_index_map[(source_file, idx)] = chunk.metadata["chunk_id"]

    BATCH_SIZE = 5
    batches = list(batch_chunks(filtered_chunks, BATCH_SIZE))
    queue: asyncio.Queue = asyncio.Queue()

    llm_adapter = OllamaLLMAdapter(get_llm())
    extractor = LLMEntityRelationExtractor(llm=llm_adapter)

    async def process_batch(chunk_batch: List[Document]):
        nonlocal completed_chunks
        batch_start_time = time.time()
        log.info(f"[{ingest_id}] >>> process_batch started with {len(chunk_batch)} chunks")
        try:
            chunk_metadata_map: Dict[str, Dict[str, Any]] = {}
            all_entities: List[ExtractedEntity] = []
            
            for ch in chunk_batch:
                cid = ch.metadata["chunk_id"]
                chunk_metadata_map[cid] = ch.metadata
                
                try:
                    graph = await extractor.run(ch.page_content)
                    
                    extracted = convert_neo4j_graph_to_extracted_entities(
                        graph, cid, ch.metadata
                    )
                    all_entities.extend(extracted)
                except Exception as e:
                    log.error(f"[{ingest_id}] Error extracting from chunk {cid}: {e}")
                    continue

            log.info(f"[{ingest_id}] Parsed {len(all_entities)} entities from neo4j-graphrag")
            entities = validate_chunk_id_mapping(all_entities, list(chunk_metadata_map.keys()))
            relationships = extract_relationships_from_entities(entities)
            sync_relationships(relationships)
            entities = await enrich_entities_with_detailed_models(entities, chunk_metadata_map)
            sync_entities_and_chunks(entities, list(chunk_metadata_map.keys()))
            log.info(f"Extracted {len(relationships)} relationships: {relationships[:3]}...")

            graph = get_neo4j_graph()
            for ch in chunk_batch:
                cid = ch.metadata["chunk_id"]
                graph.query("MATCH (c:Chunk {id: $cid}) SET c.entity_checked = true", {"cid": cid})

            completed_chunks += len(chunk_batch)
            await queue.put({
                "progress": round(completed_chunks / total_chunks, 3),
                "status": "processing",
                "filename": filename,
                "processed_chunks": len(chunk_batch),
            })
        except Exception as e:
            log.exception(f"[{ingest_id}] Error in process_batch: {e}")
            await queue.put({"status": "error", "message": str(e)})
        finally:
            log.info(
                f"[{ingest_id}] <<< process_batch completed in {time.time() - batch_start_time:.2f}s"
            )

    tasks = [asyncio.create_task(process_batch(batch)) for batch in batches]

    while True:
        if all(t.done() for t in tasks):
            while not queue.empty():
                update = await queue.get()
                if progress_callback:
                    yield update
            break
        try:
            update = await asyncio.wait_for(queue.get(), timeout=1)
            if progress_callback:
                yield update
            if update.get("status") == "error":
                break
        except asyncio.TimeoutError:
            pass

    try:
        for idx, doc in enumerate(raw_docs):
            source_file = doc.metadata.get("source_file")
            if not source_file:
                continue
            image_chunk_id = chunk_index_map.get((source_file, idx))
            if not image_chunk_id:
                continue
            b64 = doc.metadata.get("orig_elements")
            if not b64:
                continue
            try:
                compressed = base64.b64decode(b64)
                json_str = zlib.decompress(compressed).decode("utf-8")
            except Exception:
                log.warning(f"[{idx}] Could not decompress original elements")
                continue
            try:
                elements = json.loads(json_str)
            except Exception:
                log.warning(f"[{idx}] Could not parse original elements JSON")
                continue
            img_elem = next((el for el in elements if el.get("type") == "Image"), None)
            if not img_elem:
                continue
            img_b64 = img_elem.get("metadata", {}).get("image_base64")
            if not img_b64:
                continue

            context = " ".join(
                [
                    raw_docs[idx - 1].page_content if idx > 0 else "",
                    raw_docs[idx].page_content,
                    raw_docs[idx + 1].page_content if idx + 1 < len(raw_docs) else "",
                ]
            ).strip()

            context_chunk_ids = [
                chunk_index_map.get((source_file, idx - 1)),
                image_chunk_id,
                chunk_index_map.get((source_file, idx + 1)),
            ]
            context_chunk_ids = [cid for cid in context_chunk_ids if cid]

            raw_prompt = """
            Describe the picture and use the text as context.
            {context}
            """
            full_prompt = raw_prompt.format(context=context)
            response = await _llm.generate_structured_output(
                prompt=full_prompt,
                output_model=ImageDescription,
                images=[img_b64],
            )

            analysis_dict = (
                response.model_dump()
                if hasattr(response, "model_dump")
                else (
                    response.get("data").model_dump()
                    if isinstance(response, dict) and hasattr(response.get("data"), "model_dump")
                    else response if isinstance(response, dict) else ImageDescription.model_validate_json(response).model_dump()
                )
            )

            store_and_index_image_descriptions(
                chunk_id=image_chunk_id,
                image_analysis=analysis_dict,
                filename=source_file,
                mentioned_in_chunks=context_chunk_ids,
            )
    except Exception:
        log.exception("Image analysis pass failed (continuing)")

    if progress_callback:
        yield {"status": "complete", "progress": 1.0, "filename": filename}
    log.info(f"[{ingest_id}] <<< ingest completed in {time.time() - start_time:.2f}s")


async def delete_from_vectorstore(filename: str):
    """
    Entfernt alle persistierten Daten für einen gegebenen Dateinamen aus Neo4j (Dokument, Chunks, verwaiste Entitäten).

    Args:
        filename: Der Dateiname, dessen Daten entfernt werden sollen.
    """
    try:
        graph = get_neo4j_graph()
        cypher = """
        MATCH (d:Document {name: $filename})
        OPTIONAL MATCH (d)-[:HAS_CHUNK]->(c:Chunk)
        OPTIONAL MATCH (e)-[r:MENTIONED_IN]->(c)
        WITH d, collect(DISTINCT c) AS chunks, collect(DISTINCT e) AS maybeEntities

        FOREACH (x IN chunks | DETACH DELETE x)
        DETACH DELETE d

        WITH maybeEntities
        UNWIND maybeEntities AS e
        WITH DISTINCT e
        WHERE e IS NOT NULL AND NOT (e)-[:MENTIONED_IN]->(:Chunk)
        DETACH DELETE e
        """
        graph.query(cypher, {"filename": filename})
        log.info(f"Successfully deleted all data for file: {filename}")
    except Exception as e:
        log.error(f"Failed to delete vectorstore documents for {filename}: {e}")

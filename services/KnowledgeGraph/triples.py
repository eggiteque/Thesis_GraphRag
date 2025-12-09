"""
Triple-Extraktion und Entity-Anreicherung für das KnowledgeGraph-System.

Dieses Modul verwaltet die Extraktion von Entities und Relationships
aus Text-Chunks und die Anreicherung mit detaillierten Modellen.
"""
import json
import asyncio
import time
import math
import logging
from typing import List, Dict, Any, Union
from collections import defaultdict
from itertools import islice

from .utils import parse_raw_objects_to_entities  

from config.init_things import get_llm
from langchain.schema import SystemMessage
from services.llm_api import DEFAULT_EXTRACTION_MODE

from services.common import MasterDocument, Relationship, ExtractionResult, ExtractedEntity, AllEntities

log = logging.getLogger("triples")

def validate_entities_against_text(entities: List[ExtractedEntity], chunks: List[dict]) -> List[ExtractedEntity]:
    """
    Validiert Entities gegen den Quelltext.

    Args:
        entities: Liste von Entities zum Validieren.
        chunks: Liste von Chunks mit Text.

    Returns:
        List[ExtractedEntity]: Liste von validierten Entities.
    """
    chunk_map = {c['chunk_id']: c['text'] for c in chunks}
    valid_entities = []
    
    for entity in entities:
        chunk_text = chunk_map.get(entity.chunk_id, "")
        if not chunk_text:
            log.warning(f"No text found for chunk {entity.chunk_id}")
            continue
        
        entity_name = entity.entity_name.lower() if entity.entity_name else ""
        chunk_text_lower = chunk_text.lower()
        
        if not entity_name:
            log.warning(f"Entity has no name in chunk {entity.chunk_id}")
            continue
            
        name_parts = [part.strip() for part in entity_name.replace('_', ' ').split() if len(part.strip()) > 2]
        
        found_match = False
        if len(entity_name) > 2 and entity_name in chunk_text_lower:
            found_match = True
        elif name_parts:
            for part in name_parts:
                if part.lower() in chunk_text_lower:
                    found_match = True
                    break
        
        if not found_match:
            if entity.relations:
                log.warning(f"Entity '{entity.entity_name}' not found in text, but keeping due to relations.")
                valid_entities.append(entity)
                continue
            log.warning(f"Entity '{entity.entity_name}' not found in chunk {entity.chunk_id}")
            continue

            
        valid_entities.append(entity)
    
    log.info(f"Validated {len(valid_entities)} out of {len(entities)} entities against source text")
    return valid_entities

def ensure_chunk_id_in_entities(entities: List[ExtractedEntity], chunk_metadata_map: dict) -> List[ExtractedEntity]:
    """
    Stellt sicher, dass alle Entities eine gültige Chunk-ID haben.

    Args:
        entities: Liste von Entities.
        chunk_metadata_map: Dictionary mit Chunk-Metadaten.

    Returns:
        List[ExtractedEntity]: Liste von verarbeiteten Entities mit gültigen Chunk-IDs.
    """
    processed_entities = []
    
    for entity in entities:
        try:
            entity_chunk_id = None
            
            if hasattr(entity, 'chunk_id') and entity.chunk_id:
                entity_chunk_id = entity.chunk_id
            elif entity.properties.get("chunk_id"):
                entity_chunk_id = entity.properties["chunk_id"]
            
            if not entity_chunk_id:
                log.warning(f"Entity {getattr(entity, 'entity_name', 'UNKNOWN')} missing chunk_id, skipping")
                continue
            
            if entity_chunk_id not in chunk_metadata_map:
                log.warning(f"Entity {getattr(entity, 'entity_name', 'UNKNOWN')} has chunk_id {entity_chunk_id} not in metadata map")
                continue
            
            entity.chunk_id = entity_chunk_id  
            entity.properties["chunk_id"] = entity_chunk_id
            
            chunk_metadata = chunk_metadata_map[entity_chunk_id]
            source_file = chunk_metadata.get("source_file", "unknown_file")
            entity.properties["source_file"] = source_file
            
            if hasattr(entity, 'relations') and entity.relations:
                for relation in entity.relations:
                    if hasattr(relation, 'properties'):
                        relation.properties.update({
                            "chunk_id": entity_chunk_id,
                            "source_file": source_file
                        })
                    else:
                        relation.properties = {
                            "chunk_id": entity_chunk_id,
                            "source_file": source_file
                        }
            
            processed_entities.append(entity)
            
        except Exception as e:
            log.error(f"Error processing entity {getattr(entity, 'entity_name', 'UNKNOWN')}: {e}")
            continue
    
    log.info(f"Processed {len(processed_entities)} out of {len(entities)} entities for chunk mapping")
    return processed_entities

async def extract_triples_batch(chunks: List[dict], batch_chunk_metadata_map: dict, retries: int = 3) -> List[ExtractedEntity]:
    """
    Extrahiert Triples aus einem Batch von Chunks.

    Args:
        chunks: Liste von Chunks zum Verarbeiten.
        batch_chunk_metadata_map: Dictionary mit Chunk-Metadaten für den Batch.
        retries: Anzahl der Wiederholungsversuche bei Fehlern.

    Returns:
        List[ExtractedEntity]: Liste von extrahierten Entities.
    """
    llm = get_llm()
    valid_chunk_ids = list(batch_chunk_metadata_map.keys())
    
    prompt_body = "\n".join(f"# Chunk ID: {chunk['chunk_id']}\n{chunk['text'].strip()}\n" for chunk in chunks)
    
    valid_labels = list({entity.__fields__['kind'].default for entity in AllEntities.__args__ if 'kind' in entity.__fields__})
    
    prompt = f"""
    YOU MUST NOT CHANGE THE LANGUAGE OF THE ENTITIES ALL INFORMATION NEEDS TO BE IN THE SAME LANGUAGE AS THE TEXT.
    Extract ALL meaningful entities and their relationships from the provided text chunks. Every extracted object MUST have an "entity_name" field with a meaningful, specific name
    Every object MUST have a "chunk_id" from this list: {valid_chunk_ids} Every object MUST have a "label" from this list: {valid_labels}
    Each entity has relations to other entities. Do not list self-relations. For each relation, only include links to distinct entities.
    TEXT CHUNKS TO ANALYZE:
    {prompt_body}
    """
    _llm_semaphore = asyncio.Semaphore(5)
    for attempt in range(1, retries + 1):
        try:
            async with _llm_semaphore:
                start = time.perf_counter()
                log.info(f"Sending {len(chunks)} chunks to LLM (attempt {attempt})")
                
                if DEFAULT_EXTRACTION_MODE == "ollama_client":
                    extraction_result = await llm.generate_structured_output(prompt, output_model=ExtractionResult)
                    extracted_entities = extraction_result.objects
                else:
                    response_text = await llm.ainvoke(prompt)
                    clean_response = response_text.replace("```json", "").replace("```", "").strip()
                    
                    try:
                        response_data = json.loads(clean_response)
                        if isinstance(response_data, dict) and 'objects' in response_data:
                            master_doc = MasterDocument(**response_data)
                        elif isinstance(response_data, list):
                            master_doc = MasterDocument(objects=response_data)
                        else:
                            log.warning(f"Unexpected response format: {type(response_data)}")
                            master_doc = MasterDocument(objects=[])
                    except json.JSONDecodeError as e:
                        log.error(f"Failed to parse JSON response: {e}")
                        log.debug(f"Raw response: {clean_response[:500]}...")
                        continue
                extracted_entities = parse_raw_objects_to_entities(extracted_entities) 
                
                extracted_entities = ensure_chunk_id_in_entities(extracted_entities, batch_chunk_metadata_map)
                
                extracted_entities = validate_entities_against_text(extracted_entities, chunks)
                
                valid_entities = [e for e in extracted_entities if e.properties.get("chunk_id") in batch_chunk_metadata_map]
                
                if len(valid_entities) != len(extracted_entities):
                    log.warning(f"Filtered out {len(extracted_entities) - len(valid_entities)} entities with invalid chunk_ids")

                duration = time.perf_counter() - start
                log.info(f"LLM extracted {len(valid_entities)} valid entities in {duration:.2f} seconds")
                
                return valid_entities
                
        except Exception as e:
            log.error(f"[Attempt {attempt}] Triple extraction failed: {e}")
            if attempt < retries:
                log.info(f"Retrying in 0.3 seconds...")
                await asyncio.sleep(0.3)
            else:
                log.error("All retry attempts failed")
    
    return []

async def extract_triples_parallel(chunks: List[dict], chunk_metadata_map: dict, batch_size: int = 3) -> List[ExtractedEntity]:
    """
    Extrahiert Triples parallel aus mehreren Chunks.

    Args:
        chunks: Liste von Chunks zum Verarbeiten.
        chunk_metadata_map: Dictionary mit Chunk-Metadaten.
        batch_size: Größe der Batches für parallele Verarbeitung.

    Returns:
        List[ExtractedEntity]: Liste von extrahierten Entities.
    """
    if not chunks:
        log.warning("No chunks provided for extraction")
        return []
    
    if not chunk_metadata_map:
        log.warning("No chunk metadata provided")
        return []
    
    total_batches = math.ceil(len(chunks) / batch_size)
    batches = [chunks[i:i + batch_size] for i in range(0, len(chunks), batch_size)]

    log.info(f"Processing {len(chunks)} chunks in {len(batches)} batches (batch_size={batch_size})")
    start_all = time.perf_counter()

    async def process_batch(batch_index: int, batch: List[dict]):
        batch_id = f"batch_{batch_index + 1}"
        log.info(f"[{batch_id}] Starting processing of {len(batch)} chunks")
        
        await asyncio.sleep(0.3 * batch_index)
        
        start = time.perf_counter()
        try:
            batch_chunk_metadata_map = {
                c["chunk_id"]: chunk_metadata_map[c["chunk_id"]] 
                for c in batch if c["chunk_id"] in chunk_metadata_map
            }
            
            if len(batch_chunk_metadata_map) != len(batch):
                log.warning(f"[{batch_id}] Some chunks missing metadata: {len(batch)} chunks, {len(batch_chunk_metadata_map)} with metadata")
            
            result = await extract_triples_batch(batch, batch_chunk_metadata_map)
            duration = time.perf_counter() - start
            
            log.info(f"[{batch_id}] Completed in {duration:.2f}s - extracted {len(result)} entities")
            return result
            
        except Exception as e:
            duration = time.perf_counter() - start
            log.error(f"[{batch_id}] Failed after {duration:.2f}s: {e}")
            return []

    results = await asyncio.gather(
        *(process_batch(i, batch) for i, batch in enumerate(batches)), 
        return_exceptions=True
    )
    
    duration_all = time.perf_counter() - start_all
    log.info(f"All {len(batches)} batches completed in {duration_all:.2f} seconds")

    all_entities: List[ExtractedEntity] = []
    successful_batches = 0
    
    for batch_index, result in enumerate(results):
        if isinstance(result, Exception):
            log.error(f"Batch {batch_index + 1} failed with exception: {result}")
            continue
        elif isinstance(result, list):
            all_entities.extend(result)
            successful_batches += 1
        else:
            log.warning(f"Batch {batch_index + 1} returned unexpected result type: {type(result)}")

    log.info(f"Successfully processed {successful_batches}/{len(batches)} batches")
    log.info(f"Total entities extracted: {len(all_entities)}")
    
    valid_entities = []
    for entity in all_entities:
        chunk_id = entity.properties.get("chunk_id")
        entity_name = getattr(entity, 'entity_name', 'UNKNOWN')
        
        if not chunk_id:
            log.warning(f"Entity {entity_name} missing chunk_id, skipping")
            continue
            
        if chunk_id not in chunk_metadata_map:
            log.warning(f"Entity {entity_name} has invalid chunk_id {chunk_id}, skipping")
            continue
            
        valid_entities.append(entity)

    if len(valid_entities) != len(all_entities):
        log.warning(f"Final validation filtered out {len(all_entities) - len(valid_entities)} entities")
    
    log.info(f"Final result: {len(valid_entities)} valid entities ready for storage")
    return valid_entities

def setattr_safe(obj, attr, value):
    """
    Setzt ein Attribut sicher auf einem Objekt, auch wenn es nicht im Schema definiert ist.

    Args:
        obj: Das Objekt, auf dem das Attribut gesetzt werden soll.
        attr: Der Attributname.
        value: Der Attributwert.
    """
    try:
        if hasattr(obj, '__fields__'):
            if attr in obj.__fields__:
                setattr(obj, attr, value)
            else:
                if not hasattr(obj, 'properties'):
                    obj.properties = {}
                obj.properties[attr] = value
        else:
            if hasattr(obj, attr):
                setattr(obj, attr, value)
            else:
                if not hasattr(obj, 'properties'):
                    obj.properties = {}
                obj.properties[attr] = value
    except Exception as e:
        log.warning(f"Could not set attribute {attr} on object: {e}")
        if not hasattr(obj, 'properties'):
            obj.properties = {}
        obj.properties[attr] = value

async def enrich_entities_with_detailed_models(entities: List[ExtractedEntity], chunk_metadata_map: dict, retries: int = 3) -> List[ExtractedEntity]:
    """
    Reichert Entities mit detaillierten Modellen an.

    Args:
        entities: Liste von Entities zum Anreichern.
        chunk_metadata_map: Dictionary mit Chunk-Metadaten.
        retries: Anzahl der Wiederholungsversuche bei Fehlern.

    Returns:
        List[ExtractedEntity]: Liste von angereicherten Entities.
    """
    if not entities:
        log.info("No entities to enrich")
        return []

    llm = get_llm()
    _llm_semaphore = asyncio.Semaphore(5)
    enriched_entities = []

    kind_to_model = {
        cls.__fields__['kind'].default: cls
        for cls in AllEntities.__args__
        if hasattr(cls, '__fields__') and 'kind' in cls.__fields__
    }

    chunk_text_map = {
        chunk_id: meta.get('text', '')
        for chunk_id, meta in chunk_metadata_map.items()
    }

    log.info(f"Enriching {len(entities)} entities with detailed models")

    for i, entity in enumerate(entities):
        entity_name = getattr(entity, 'entity_name', f'Entity_{i}')
        kind_label = getattr(entity, 'label', None) or getattr(entity, 'kind', None) or "named_entity"
        chunk_id = getattr(entity, 'chunk_id', None) or entity.properties.get('chunk_id')

        if not chunk_id:
            log.warning(f"[ENRICH] Entity '{entity_name}' has no chunk_id, skipping")
            continue

        chunk_text = chunk_text_map.get(chunk_id, '')
        if not chunk_text.strip():
            log.warning(f"[ENRICH] No text found for chunk {chunk_id} (entity: {entity_name})")
            enriched_entities.append(entity)
            continue

        detailed_model = kind_to_model.get(kind_label)
        if not detailed_model:
            log.info(f"[ENRICH] No detailed model for '{kind_label}', using generic enrichment for {entity_name}")
            setattr_safe(entity, "label", kind_label.title())
            setattr_safe(entity, "kind", kind_label)
            if not getattr(entity, "description", None) and not entity.properties.get("description"):
                setattr_safe(entity, "description", f"A {kind_label} entity mentioned in the document")
            enriched_entities.append(entity)
            continue

        prompt = f"""
        YOU MUST NOT CHANGE THE LANGUAGE OF THE ENTITIES. ALL INFORMATION NEEDS TO BE IN THE SAME LANGUAGE AS THE TEXT.
        Analyze the entity "{entity_name}" of type "{kind_label}" from the following text chunk.
        Provide ONLY factual information explicitly contained in the text.
        Do not add external knowledge or assumptions.

        Source text:
        {chunk_text}
        """

        success = False
        for attempt in range(1, retries + 1):
            try:
                async with _llm_semaphore:
                    start = time.perf_counter()
                    log.debug(f"[ENRICH] Processing '{entity_name}' ({kind_label}) [Attempt {attempt}]")

                    detailed_response = await llm.generate_structured_output(prompt, detailed_model)

                    setattr_safe(detailed_response, 'entity_name', getattr(detailed_response, 'entity_name', entity_name))
                    setattr_safe(detailed_response, 'chunk_id', chunk_id)

                    model_kind_field = detailed_model.__fields__.get('kind')
                    if model_kind_field and model_kind_field.default:
                        setattr_safe(detailed_response, 'kind', model_kind_field.default)
                        setattr_safe(detailed_response, 'label', model_kind_field.default.title())
                    else:
                        setattr_safe(detailed_response, 'kind', kind_label)
                        setattr_safe(detailed_response, 'label', kind_label.title())

                    for k, v in entity.properties.items():
                        if not hasattr(detailed_response, k) or getattr(detailed_response, k, None) is None:
                            setattr_safe(detailed_response, k, v)

                    enriched_entities.append(detailed_response)
                    duration = time.perf_counter() - start
                    log.debug(f"[ENRICH] Successfully enriched '{entity_name}' in {duration:.2f}s")
                    success = True
                    break

            except Exception as e:
                log.error(f"[ENRICH] Attempt {attempt} failed for entity '{entity_name}': {e}")
                if attempt < retries:
                    await asyncio.sleep(0.3)

        if not success:
            log.warning(f"[ENRICH] All enrichment attempts failed for '{entity_name}', using fallback")
            try:
                fallback_entity = detailed_model(
                    entity_name=entity_name,
                    chunk_id=chunk_id,
                    **{k: v for k, v in entity.properties.items() if k in detailed_model.__fields__}
                )

                for k, v in entity.properties.items():
                    if k not in detailed_model.__fields__:
                        setattr_safe(fallback_entity, k, v)

                if hasattr(entity, 'relations'):
                    setattr_safe(fallback_entity, 'relations', entity.relations)

                model_kind_field = detailed_model.__fields__.get('kind')
                if model_kind_field and model_kind_field.default:
                    setattr_safe(fallback_entity, 'kind', model_kind_field.default)
                    setattr_safe(fallback_entity, 'label', model_kind_field.default.title())

                enriched_entities.append(fallback_entity)

            except Exception as fallback_error:
                log.error(f"[ENRICH] Fallback creation failed for '{entity_name}': {fallback_error}")
                enriched_entities.append(entity)

    log.info(f"[ENRICH] Completed enrichment: {len(enriched_entities)} entities processed")
    return enriched_entities

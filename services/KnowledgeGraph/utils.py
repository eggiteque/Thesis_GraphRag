"""
Hilfsfunktionen für KnowledgeGraph-Verarbeitung.

Dieses Modul stellt Utility-Funktionen für Entity-Extraktion,
Parsing und Validierung bereit.
"""
import logging
from typing import List, Dict, Any, Optional, Union
from services.common import MasterDocument, ExtractedEntity, ExtractedRelation, Relationship

log = logging.getLogger("utils")

def extract_entity_name(obj: Any, obj_dict: Dict[str, Any]) -> Optional[str]:
    """
    Extrahiert den Entity-Namen aus einem Objekt oder Dictionary.

    Args:
        obj: Das Objekt mit möglichen Entity-Namen-Feldern.
        obj_dict: Dictionary mit möglichen Entity-Namen-Feldern.

    Returns:
        Optional[str]: Der extrahierte Entity-Name oder None.
    """
    name_fields = [
        'entity_name', 'name', 'title', 'label', 'designation', 
        'node_name', 'id_value', 'filename', 'law_name'
    ]
    
    for field in name_fields:
        name = getattr(obj, field, None)
        if name and isinstance(name, str) and name.strip():
            return name.strip()
    
    for field in name_fields:
        name = obj_dict.get(field)
        if name and isinstance(name, str) and name.strip():
            return name.strip()
    
    description = obj_dict.get('description', '')
    if description and isinstance(description, str):
        desc_parts = description.split(',')
        if desc_parts:
            potential_name = desc_parts[0].strip()
            if len(potential_name) > 0 and len(potential_name) < 100:
                return potential_name
    
    
    kind = obj_dict.get('kind', obj_dict.get('type', ''))
    chunk_id = obj_dict.get('chunk_id', '')
    if kind and chunk_id:
        return f"{kind}_{chunk_id.split('_')[-1] if '_' in chunk_id else chunk_id}"
    
    return None

def extract_chunk_id(obj: Any, obj_dict: Dict[str, Any]) -> Optional[str]:
    """
    Extrahiert die Chunk-ID aus einem Objekt oder Dictionary.

    Args:
        obj: Das Objekt mit möglicher Chunk-ID.
        obj_dict: Dictionary mit möglicher Chunk-ID.

    Returns:
        Optional[str]: Die extrahierte Chunk-ID oder None.
    """
    chunk_id = getattr(obj, 'chunk_id', None)
    if chunk_id and isinstance(chunk_id, str):
        return chunk_id.strip()
    
    chunk_id = obj_dict.get('chunk_id')
    if chunk_id and isinstance(chunk_id, str):
        return chunk_id.strip()
    
    return None

def extract_label(obj: Any, obj_dict: Dict[str, Any]) -> str:
    """
    Extrahiert das Label aus einem Objekt oder Dictionary.

    Args:
        obj: Das Objekt mit möglichem Label.
        obj_dict: Dictionary mit möglichem Label.

    Returns:
        str: Das extrahierte Label oder "named_entity" als Standard.
    """
    label_fields = ['label', 'kind', 'type']
    
    for field in label_fields:
        label = getattr(obj, field, None) or obj_dict.get(field)
        if label and isinstance(label, str) and label.strip():
            return label.strip()
    
    return "named_entity"

def clean_properties(obj_dict: Dict[str, Any], exclude_fields: set) -> Dict[str, Any]:
    """
    Bereinigt Properties, entfernt leere Werte und ausgeschlossene Felder.

    Args:
        obj_dict: Das Dictionary mit Properties.
        exclude_fields: Set von Feldnamen, die ausgeschlossen werden sollen.

    Returns:
        Dict[str, Any]: Bereinigtes Dictionary mit Properties.
    """
    properties = {}
    
    for key, value in obj_dict.items():
        if key in exclude_fields:
            continue
            
        if value is None or (isinstance(value, str) and not value.strip()):
            continue
            
        if isinstance(value, (list, dict)) and not value:
            continue
            
        if isinstance(value, str):
            cleaned_value = value.strip()
            if cleaned_value:
                properties[key] = cleaned_value
        else:
            properties[key] = value
    
    return properties

def parse_relations(obj_dict: Dict[str, Any], entity_name: str, chunk_id: str) -> List[ExtractedRelation]:
    """
    Parst Relations aus einem Dictionary.

    Args:
        obj_dict: Dictionary mit Relations-Daten.
        entity_name: Name der Entity.
        chunk_id: Die Chunk-ID.

    Returns:
        List[ExtractedRelation]: Liste von extrahierten Relations.
    """
    relations = []

    relation_fields = ['relations', 'relationships', 'related_entities']
    rels_data = None
    
    for field in relation_fields:
        rels_data = obj_dict.get(field)
        if rels_data:
            break
    
    if not rels_data or not isinstance(rels_data, list):
        return relations
    
    for i, rel in enumerate(rels_data):
        try:
            if not isinstance(rel, dict):
                log.warning(f"Skipping non-dict relation {i} for entity {entity_name}")
                continue

            target_fields = ['entity', 'end', 'target', 'related_to']
            target = None
            for field in target_fields:
                target = rel.get(field)
                if target and isinstance(target, str) and target.strip():
                    target = target.strip()
                    break
            
            if not target:
                log.warning(f"Skipping relation {i} for entity {entity_name}: no valid target")
                continue

            type_fields = ['relation', 'type', 'relationship_type', 'predicate']
            relation_type = None
            for field in type_fields:
                relation_type = rel.get(field)
                if relation_type and isinstance(relation_type, str) and relation_type.strip():
                    relation_type = relation_type.strip()
                    break
            
            if not relation_type:
                relation_type = "RELATED_TO"

            rel_props = rel.get("properties", {})
            if not isinstance(rel_props, dict):
                rel_props = {}
            
            rel_props = clean_properties(rel_props, set())
            rel_props["chunk_id"] = chunk_id
            
            relations.append(ExtractedRelation(
                chunk_id=chunk_id,
                entity=target,
                relation=relation_type,
                properties=rel_props
            ))
            
        except Exception as rel_error:
            log.warning(f"Failed to parse relationship {i} for entity {entity_name}: {rel} - {rel_error}")
            continue
    
    return relations

def parse_raw_objects_to_entities(raw_objects: List[Any]) -> List[ExtractedEntity]:
    """
    Konvertiert rohe Objekte in ExtractedEntity-Objekte.

    Args:
        raw_objects: Liste von rohen Objekten (Dictionaries, Pydantic-Modelle, etc.).

    Returns:
        List[ExtractedEntity]: Liste von extrahierten Entities.
    """
    entities = []
    
    if not raw_objects:
        log.warning("No objects to parse")
        return entities
    
    log.info(f"Parsing {len(raw_objects)} raw objects into entities")
    
    for i, obj in enumerate(raw_objects):
        try:
            if hasattr(obj, 'model_dump'):
                obj_dict = obj.model_dump()
            elif hasattr(obj, 'dict'):
                obj_dict = obj.dict()
            elif hasattr(obj, '__dict__'):
                obj_dict = obj.__dict__.copy()
            elif isinstance(obj, dict):
                obj_dict = obj.copy()
            else:
                log.warning(f"Cannot convert object {i} to dictionary: {type(obj)}")
                continue
            
            entity_name = extract_entity_name(obj, obj_dict)
            if not entity_name:
                log.warning(f"Object {i} has no valid entity name, attempting to generate one from available data")
                
                description = obj_dict.get('description', '')
                if description and len(description) < 50:
                    entity_name = f"Entity_{i}_{description[:20].replace(' ', '_')}"
                else:
                    entity_name = f"Entity_{i}"
                log.info(f"Generated fallback name: {entity_name}")
            
            chunk_id = extract_chunk_id(obj, obj_dict)
            if not chunk_id:
                log.error(f"Object {i} (entity: {entity_name}) has no chunk_id - this is required")
                continue
            
            label = extract_label(obj, obj_dict)
            
            exclude_fields = {
                "entity_name", "name", "title", "designation", "node_name", 
                "chunk_id", "relations", "relationships", "related_entities",
                "kind", "label", "type"
            }
            properties = clean_properties(obj_dict, exclude_fields)
            properties["chunk_id"] = chunk_id
            properties["label"] = label
            
            relations = parse_relations(obj_dict, entity_name, chunk_id)
            
            entity = ExtractedEntity(
                entity_name=entity_name,
                label=label,
                properties=properties,
                relations=relations,
                chunk_id=chunk_id
            )
            
            entities.append(entity)
            log.debug(f"Successfully parsed entity: {entity_name} (label: {label}, chunk: {chunk_id})")
            
        except Exception as e:
            log.error(f"Failed to parse object {i} into ExtractedEntity: {e}")
            log.debug(f"Problematic object: {obj}")
            continue
    
    log.info(f"Successfully parsed {len(entities)} entities from MasterDocument")
    return entities

def validate_chunk_id_mapping(entities: List[ExtractedEntity], valid_chunk_ids: List[str]) -> List[ExtractedEntity]:
    """
    Validiert Entities gegen eine Liste von gültigen Chunk-IDs.

    Args:
        entities: Liste von Entities zum Validieren.
        valid_chunk_ids: Liste von gültigen Chunk-IDs.

    Returns:
        List[ExtractedEntity]: Liste von validierten Entities.
    """
    if not valid_chunk_ids:
        log.warning("No valid chunk_ids provided for validation")
        return entities
    
    valid_chunk_ids_set = set(valid_chunk_ids)
    valid_entities = []
    
    log.info(f"Validating {len(entities)} entities against {len(valid_chunk_ids)} valid chunk IDs")
    
    for entity in entities:
        try:
            chunk_id = None
            if hasattr(entity, 'chunk_id') and entity.chunk_id:
                chunk_id = entity.chunk_id
            elif entity.properties.get("chunk_id"):
                chunk_id = entity.properties["chunk_id"]
            
            if not chunk_id:
                log.warning(f"Entity {entity.entity_name} has no chunk_id, skipping")
                continue
            
            if chunk_id not in valid_chunk_ids_set:
                log.warning(f"Entity {entity.entity_name} has invalid chunk_id {chunk_id}")
                potential_matches = [cid for cid in valid_chunk_ids if chunk_id in cid or cid in chunk_id]
                if potential_matches:
                    new_chunk_id = potential_matches[0]
                    log.info(f"Remapping chunk_id from {chunk_id} to {new_chunk_id} for entity {entity.entity_name}")
                    chunk_id = new_chunk_id
                    entity.chunk_id = chunk_id
                    entity.properties["chunk_id"] = chunk_id
                else:
                    log.warning(f"No similar chunk_id found for {chunk_id}, skipping entity {entity.entity_name}")
                    continue
            
            entity.properties["chunk_id"] = chunk_id
            if hasattr(entity, 'chunk_id'):
                entity.chunk_id = chunk_id
            
            if not getattr(entity, 'label', None):
                default_label = (
                    getattr(entity, 'kind', None) or 
                    entity.properties.get('type') or 
                    entity.properties.get('kind') or 
                    entity.properties.get('label') or
                    "Entity"
                )
                try:
                    entity.label = default_label
                except Exception:
                    log.debug(f"Could not set 'label' attribute for {entity.entity_name}, adding to properties")
                    entity.properties["label"] = default_label
            
            if hasattr(entity, 'relations') and entity.relations:
                for relation in entity.relations:
                    if not relation.properties.get("chunk_id"):
                        relation.properties["chunk_id"] = chunk_id
                    
                    if not relation.entity or not relation.entity.strip():
                        log.warning(f"Removing invalid relation with empty entity for {entity.entity_name}")
                        continue
                    
                    if not relation.relation or not relation.relation.strip():
                        relation.relation = "RELATED_TO"
            
            valid_entities.append(entity)
            
        except Exception as e:
            log.error(f"Error validating entity {getattr(entity, 'entity_name', 'UNKNOWN')}: {e}")
            continue
    
    filtered_count = len(entities) - len(valid_entities)
    if filtered_count > 0:
        log.warning(f"Filtered out {filtered_count} entities with validation issues")
    
    log.info(f"Validation complete: {len(valid_entities)} valid entities")
    return valid_entities

def extract_relationships_from_entities(entities: List[ExtractedEntity]) -> List[Relationship]:
    """
    Extrahiert Relationships aus Entities.

    Args:
        entities: Liste von Entities mit Relations.

    Returns:
        List[Relationship]: Liste von extrahierten Relationships.
    """
    relationships = []
    
    for entity in entities:
        try:
            entity_name = getattr(entity, 'entity_name', getattr(entity, 'name', ''))
            if not entity_name:
                log.warning("Skipping entity with no name for relationship extraction")
                continue
            
            chunk_id = getattr(entity, 'chunk_id', None) or entity.properties.get("chunk_id", "")
            if not chunk_id:
                log.warning(f"Entity {entity_name} has no chunk_id for relationship extraction")
                continue
            
            relations = getattr(entity, 'relations', [])
            if not relations:
                continue
            
            for relation in relations:
                try:
                    if not hasattr(relation, 'entity') or not relation.entity:
                        log.warning(f"Skipping relation with no target entity for {entity_name}")
                        continue
                    
                    if not hasattr(relation, 'relation') or not relation.relation:
                        log.warning(f"Skipping relation with no type for {entity_name}")
                        continue
                    
                    rel_properties = getattr(relation, 'properties', {}) or {}
                    
                    relationships.append(Relationship(
                        start=entity_name,
                        end=relation.entity,
                        type=relation.relation,
                        chunk_id=chunk_id,
                        properties={
                            **rel_properties,
                            "source_file": entity.properties.get("source_file", "unknown_file")
                        }
                    ))
                    
                except Exception as rel_error:
                    log.error(f"Error processing relation for entity {entity_name}: {rel_error}")
                    continue
                    
        except Exception as entity_error:
            log.error(f"Error processing entity for relationship extraction: {entity_error}")
            continue
    
    log.info(f"Extracted {len(relationships)} relationships from {len(entities)} entities")
    return relationships
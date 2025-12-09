"""
Graph-Synchronisation für das KnowledgeGraph-System.

Dieses Modul verwaltet die Synchronisation von Entities und Relationships
mit der Neo4j-Datenbank.
"""
import logging
from typing import List
from services.common import ExtractedEntity, Relationship
from config.init_things import get_neo4j_graph

log = logging.getLogger("graph_sync")

def flatten_properties(data: dict, parent_key: str = "", sep: str = "_") -> dict:
    """
    Flacht verschachtelte Properties zu einem flachen Dictionary ab.

    Args:
        data: Das Dictionary mit verschachtelten Properties.
        parent_key: Der übergeordnete Schlüssel für verschachtelte Werte.
        sep: Separator für verschachtelte Schlüssel.

    Returns:
        dict: Flaches Dictionary mit Properties.
    """
    flat = {}

    for key, value in data.items():
        if value is None:
            continue

        new_key = f"{parent_key}{sep}{key}" if parent_key else key

        if isinstance(value, dict):
            nested = flatten_properties(value, new_key, sep=sep)
            flat.update(nested)
        elif isinstance(value, list):
            flat[new_key] = [str(v) if not isinstance(v, (str, int, float, bool)) else v for v in value]
        elif isinstance(value, (str, int, float, bool)):
            flat[new_key] = value
        else:
            flat[new_key] = str(value)

    return flat

def normalize_entity_name(name: str) -> str:
    """
    Normalisiert einen Entity-Namen.

    Args:
        name: Der Entity-Name.

    Returns:
        str: Normalisierter Entity-Name.
    """
    return name.strip().lower() if name else ""

def sanitize_relation_type(rel_type: str) -> str:
    """
    Bereinigt einen Relationship-Typ.

    Args:
        rel_type: Der Relationship-Typ.

    Returns:
        str: Bereinigter Relationship-Typ.
    """
    return rel_type.strip().lower().replace(" ", "_")

def sanitize_label(label: str) -> str:
    """
    Bereinigt ein Label.

    Args:
        label: Das Label.

    Returns:
        str: Bereinigtes Label.
    """
    return label.strip().replace(" ", "_").replace("-", "_") if label else "Entity"

def sync_entities_and_chunks(entities: List[ExtractedEntity], chunk_ids_in_batch: List[str]):
    """
    Synchronisiert Entities mit Chunks in Neo4j.

    Args:
        entities: Liste von Entities zum Synchronisieren.
        chunk_ids_in_batch: Liste von Chunk-IDs im Batch.
    """
    graph = get_neo4j_graph()
    total_links = 0

    for entity in entities:
        name_raw = getattr(entity, "entity_name", None)
        name = normalize_entity_name(name_raw)
        if not name:
            log.warning(f"Skipping entity with missing name: {entity}")
            continue

        label_raw = getattr(entity, "label", None) or getattr(entity, "kind", None) or "Entity"
        label = sanitize_label(label_raw)

        chunk_id = getattr(entity, "chunk_id", None) or entity.properties.get("chunk_id")
        if not chunk_id:
            log.warning(f"Skipping entity '{name}' with missing chunk_id")
            continue

        try:
            if hasattr(entity, "model_dump"):
                entity = entity.model_dump()

            props = flatten_properties({
                **entity.get("properties", {}),
                "entity_name": name
            })

            graph.query(
                f"""
                MERGE (e:`{label}` {{entity_name: $name}})
                ON CREATE SET e += $props
                ON MATCH SET e += $props
                SET e.name = $name
                WITH e
                MATCH (c:Chunk {{id: $chunk_id}})
                MERGE (e)-[r:MENTIONED_IN]->(c)
                SET r.source = 'extracted'
                """,
                {
                    "name": name,
                    "chunk_id": chunk_id,
                    "props": props
                }
            )
            total_links += 1

        except Exception as e:
            log.error(f"Failed to link entity '{name}' to chunk '{chunk_id}': {e}")

    log.info(f"[sync_entities_and_chunks] Linked {total_links} entities to chunks.")


def sync_relationships(relationships: List[Relationship]):
    """
    Synchronisiert Relationships in Neo4j.

    Args:
        relationships: Liste von Relationships zum Synchronisieren.
    """
    graph = get_neo4j_graph()
    created_rels = 0

    for rel in relationships:
        try:
            if hasattr(rel, "model_dump"):
                rel = rel.model_dump()
            if hasattr(rel["properties"], "model_dump"):
                rel["properties"] = rel["properties"].model_dump()

            start_name = normalize_entity_name(rel["start"])
            end_name = normalize_entity_name(rel["end"])
            props = flatten_properties(rel["properties"])
            chunk_id = rel["properties"].get("chunk_id")
            r_type = sanitize_relation_type(rel.get("type") or "RELATED_TO")

            if not start_name or not end_name or not chunk_id:
                log.warning(f"Skipping incomplete relationship: {rel}")
                continue

            start_label_raw = rel["properties"].get("start_label", "Entity")
            end_label_raw = rel["properties"].get("end_label", "Entity")
            start_label = sanitize_label(start_label_raw)
            end_label = sanitize_label(end_label_raw)

            query = f"""
                MERGE (a:`{start_label}` {{entity_name: $start}})
                MERGE (b:`{end_label}` {{entity_name: $end}})
                WITH a, b
                MATCH (c:Chunk {{id: $chunk_id}})
                MERGE (a)-[:MENTIONED_IN]->(c)
                MERGE (b)-[:MENTIONED_IN]->(c)
                WITH a, b
                MERGE (a)-[r:`{r_type}`]->(b)
                SET r += $props
            """

            graph.query(
                query,
                {
                    "start": start_name,
                    "end": end_name,
                    "chunk_id": chunk_id,
                    "props": props
                }
            )
            created_rels += 1

        except Exception as e:
            log.error(f"Failed to create relationship {rel.get('start')} -[{r_type}]-> {rel.get('end')}: {e}")

    log.info(f"[sync_relationships] Created {created_rels} relationships.")

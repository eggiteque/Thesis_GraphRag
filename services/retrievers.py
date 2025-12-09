"""
Retriever-Implementierungen für das GraphRAG-System.

Dieses Modul stellt drei verschiedene Retrieval-Strategien bereit:
1. VectorRetriever - Reine Vector-Ähnlichkeitssuche über Chunk-Knoten
2. EntityVectorRetriever - Vector-Ähnlichkeitssuche über Entity-Knoten
3. GraphTraversalRetriever - Graph-Traversierung basierend auf Entitäten
4. HybridRetriever - Kombiniert mehrere Retrieval-Strategien
"""
import logging
from typing import Any, Dict, List, Optional, Set, Tuple

from langchain.schema import Document
from neo4j import Driver

from config.init_things import (
    get_neo4j_graph,
    get_neo4j_vector,
    get_entity_vector,
    get_img_retriever,
)

log = logging.getLogger("retrievers")


def _safe_str(v: Any) -> str:
    """
    Konvertiert einen Wert sicher zu einem String.

    Args:
        v: Der zu konvertierende Wert.

    Returns:
        str: String-Darstellung oder leerer String wenn None.
    """
    return "" if v is None else str(v)


class VectorRetriever:
    """
    Reine Vector-Ähnlichkeitssuche über Chunk-Knoten.

    Verwendet den bestehenden Neo4jVector (Index 'retrieval'), der in init_things.py erstellt wurde.
    """

    def __init__(self, top_k: int = 5):
        """
        Initialisiert den VectorRetriever.

        Args:
            top_k: Anzahl der Top-Ergebnisse, die zurückgegeben werden sollen.
        """
        self.top_k = top_k
        log.info(f"[VectorRetriever] Initializing VectorRetriever with top_k={top_k}")
        log.info(f"[VectorRetriever] Getting Neo4j vector store...")
        self.vector_store = get_neo4j_vector()
        log.info(f"[VectorRetriever] Vector store obtained successfully")

    async def retrieve(self, query: str, top_k: Optional[int] = None) -> List[Document]:
        """
        Führt eine Vector-Ähnlichkeitssuche durch.

        Args:
            query: Die Suchanfrage.
            top_k: Anzahl der Top-Ergebnisse (überschreibt self.top_k falls angegeben).

        Returns:
            List[Document]: Liste von abgerufenen Dokumenten mit Metadaten.
        """
        k = top_k or self.top_k
        try:
            log.info(f"[VectorRetriever] Starting retrieval with query: {query[:100]}...")
            log.info(f"[VectorRetriever] Vector store initialized: {self.vector_store is not None}")
            log.info(f"[VectorRetriever] This will generate embeddings for the query (may take 10-30s on first call)...")
            log.info(f"[VectorRetriever] Calling asimilarity_search_with_score with k={k}...")
            import time
            start_time = time.time()
            docs_and_scores = await self.vector_store.asimilarity_search_with_score(query, k=k)
            elapsed = time.time() - start_time
            log.info(f"[VectorRetriever] Search completed in {elapsed:.2f}s, got {len(docs_and_scores)} results")

            documents: List[Document] = []
            for doc, score in docs_and_scores:
                md = dict(doc.metadata or {})
                md["retrieval_method"] = "vector_only"
                md["source_type"] = "chunk"
                md["score"] = float(score)
                md.setdefault("chunk_id", md.get("chunk_id") or md.get("id"))
                md.setdefault("type", "chunk")

                documents.append(
                    Document(
                        page_content=doc.page_content,
                        metadata=md,
                    )
                )

            log.info(f"[VectorRetriever] Retrieved {len(documents)} chunk documents")
            return documents

        except Exception as e:
            log.error(f"[VectorRetriever] Error during retrieval: {e}", exc_info=True)
            return []


class EntityVectorRetriever:
    """
    Entity-only Retriever basierend auf Embeddings.

    Verwendet einen Neo4jVector über Entity-Knoten (Index 'entity_retrieval'),
    der in init_things.get_entity_vector() konfiguriert wird.
    """

    def __init__(self, top_k: int = 5):
        """
        Initialisiert den EntityVectorRetriever.

        Args:
            top_k: Anzahl der Top-Ergebnisse, die zurückgegeben werden sollen.
        """
        self.top_k = top_k
        self.entity_store = get_entity_vector()
        if self.entity_store is None:
            log.warning("[EntityVectorRetriever] Entity vector store not available. Entity retrieval will return empty results.")

    async def retrieve(self, query: str, top_k: Optional[int] = None) -> List[Document]:
        """
        Führt eine Entity-Vector-Ähnlichkeitssuche durch.

        Args:
            query: Die Suchanfrage.
            top_k: Anzahl der Top-Ergebnisse (überschreibt self.top_k falls angegeben).

        Returns:
            List[Document]: Liste von abgerufenen Entity-Dokumenten.
        """
        k = top_k or self.top_k
        if self.entity_store is None:
            log.warning("[EntityVectorRetriever] Entity vector store not available, returning empty results.")
            return []
        try:
            log.info(f"[EntityVectorRetriever] Searching entities with query: {query[:100]}...")
            docs_and_scores = await self.entity_store.asimilarity_search_with_score(query, k=k)

            documents: List[Document] = []
            for doc, score in docs_and_scores:
                raw_md = dict(doc.metadata or {})
                md: Dict[str, Any] = dict(raw_md)

                md["retrieval_method"] = "entity_only"
                md["source_type"] = "entity"
                md["type"] = "entity"
                md["score"] = float(score)

                md.setdefault("entity_name", raw_md.get("entity_name") or raw_md.get("name"))
                md.setdefault("entity_kind", raw_md.get("kind"))
                md.setdefault("entity_labels", raw_md.get("labels"))
                md.setdefault("entity_properties", raw_md)

                md.setdefault("chunk_id", raw_md.get("chunk_id"))
                md.setdefault("source_file", raw_md.get("source_file"))

                documents.append(
                    Document(
                        page_content=doc.page_content,
                        metadata=md,
                    )
                )

            log.info(f"[EntityVectorRetriever] Retrieved {len(documents)} entity documents")
            return documents

        except Exception as e:
            log.error(f"[EntityVectorRetriever] Error during entity retrieval: {e}", exc_info=True)
            return []


class GraphTraversalRetriever:
    """
    Reiner Graph-Traversierungs-Retriever, der:
      - Seed-Entitäten über Entity-Vector-Suche findet
      - Von diesen Entitäten zu verbundenen Entitäten über Graph-Beziehungen traversiert
      - NUR Entitäten und ihre Beziehungen zurückgibt (keine Chunks)
      - Sich auf Graph-Struktur statt Text-Inhalt konzentriert
    """

    def __init__(self, top_k: int = 5):
        """
        Initialisiert den GraphTraversalRetriever.

        Args:
            top_k: Anzahl der Top-Ergebnisse für Seed-Entity-Suche.
        """
        self.top_k = top_k
        self.entity_vector = get_entity_vector()
        self.graph = get_neo4j_graph()
        self.driver: Driver = self.graph._driver

        if self.entity_vector is None:
            log.warning("[GraphTraversalRetriever] Entity vector store not available. Graph traversal will return empty results.")

    def _entity_node_to_doc(self, node: Any, source: str) -> Document:
        """
        Konvertiert einen Entity-Knoten zu einem Document.

        Args:
            node: Der Entity-Knoten.
            source: Die Quelldatei.

        Returns:
            Document: Ein Document-Objekt mit Entity-Informationen.
        """
        props = dict(node)
        name = props.get("entity_name") or props.get("name") or ""
        kind = props.get("kind")

        lines: List[str] = []
        if name:
            if kind:
                lines.append(f"Entity: {name} ({kind})")
            else:
                lines.append(f"Entity: {name}")
        desc = props.get("description") or props.get("summary")
        if desc:
            lines.append(f"Description: {_safe_str(desc)}")

        page_content = "\n".join(lines) if lines else name

        md: Dict[str, Any] = dict(props)
        md["retrieval_method"] = "graph"
        md["source_type"] = "entity"
        md["type"] = "entity"
        if "score" in md:
            md.pop("score", None)
        md.setdefault("entity_name", name)
        md.setdefault("entity_kind", kind)
        md.setdefault("entity_labels", list(node.labels) if hasattr(node, "labels") else None)
        md.setdefault("entity_properties", props)
        md.setdefault("source_file", props.get("source_file") or source)

        return Document(page_content=page_content, metadata=md)

    def _expand_graph_from_entities(
        self,
        entity_ids: List[str],
    ) -> List[Document]:
        """
        Traversiert den Graphen von einer Liste von Entity-IDs aus, um zu finden:
          - Nachbar-Entitäten verbunden über nicht-lexikalische Beziehungen
          - KEINE Chunks (reiner Graph-Ansatz konzentriert sich nur auf Entity-Beziehungen)

        Args:
            entity_ids: Liste von Entity-IDs als Startpunkte.

        Returns:
            List[Document]: Liste von Document-Objekten für gefundene Entitäten.
        """
        if not entity_ids:
            return []

        entity_docs: List[Document] = []
        seen_entities: Set[str] = set(entity_ids)  # already have these as seed entities

        cypher = """
        MATCH (e:Entity:__KGBuilder__)
        WHERE e.entity_id IN $entity_ids OR e.id IN $entity_ids

        OPTIONAL MATCH (e)-[r]->(e2:Entity:__KGBuilder__)
          WHERE type(r) <> 'FROM_CHUNK'

        RETURN
          collect(DISTINCT e)  AS seed_entities,
          collect(DISTINCT e2) AS neighbour_entities
        """

        with self.driver.session() as session:
            rows = session.run(cypher, {"entity_ids": entity_ids})

            for row in rows:
                seed_entities = row["seed_entities"] or []
                neighbour_entities = row["neighbour_entities"] or []

                for e in seed_entities:
                    if e is None:
                        continue
                    eid = getattr(e, "element_id", None) or getattr(e, "id", None) or dict(e).get("entity_id") or dict(e).get("id")
                    if eid and eid in seen_entities:
                        continue
                    if eid:
                        seen_entities.add(eid)
                    source_file = dict(e).get("source_file")
                    entity_docs.append(self._entity_node_to_doc(e, source_file or ""))

                for e2 in neighbour_entities:
                    if e2 is None:
                        continue
                    eid = getattr(e2, "element_id", None) or getattr(e2, "id", None) or dict(e2).get("entity_id") or dict(e2).get("id")
                    if eid and eid in seen_entities:
                        continue
                    if eid:
                        seen_entities.add(eid)
                    source_file = dict(e2).get("source_file")
                    entity_docs.append(self._entity_node_to_doc(e2, source_file or ""))

        return entity_docs

    async def retrieve(self, query: str, top_k: Optional[int] = None) -> List[Document]:
        """
        Führt eine Graph-Traversierungs-Retrieval durch.

        Args:
            query: Die Suchanfrage.
            top_k: Anzahl der Top-Ergebnisse (überschreibt self.top_k falls angegeben).

        Returns:
            List[Document]: Liste von abgerufenen Entity-Dokumenten.
        """
        k = top_k or self.top_k
        if self.entity_vector is None:
            log.warning("[GraphTraversalRetriever] Entity vector store not available, returning empty results.")
            return []

        try:
            log.info(f"[GraphTraversalRetriever] Starting graph traversal retrieval for: {query[:100]}...")

            docs_and_scores = await self.entity_vector.asimilarity_search_with_score(query, k=k)
            seed_entity_docs: List[Document] = []
            seed_entity_ids: List[str] = []

            for doc, score in docs_and_scores:
                raw_md = dict(doc.metadata or {})
                md: Dict[str, Any] = dict(raw_md)
                md["retrieval_method"] = "graph"
                md["source_type"] = "entity"
                md["type"] = "entity"
                md["score"] = float(score)
                md.setdefault("entity_name", raw_md.get("entity_name") or raw_md.get("name"))
                md.setdefault("entity_kind", raw_md.get("kind"))
                md.setdefault("entity_labels", raw_md.get("labels"))
                md.setdefault("entity_properties", raw_md)

                entity_doc = Document(page_content=doc.page_content, metadata=md)
                seed_entity_docs.append(entity_doc)

                entity_id = raw_md.get("entity_id") or raw_md.get("id")
                if entity_id:
                    seed_entity_ids.append(str(entity_id))

            log.info(f"[GraphTraversalRetriever] Found {len(seed_entity_docs)} seed entities")

            entity_docs_graph: List[Document] = []
            if seed_entity_ids:
                entity_docs_graph = self._expand_graph_from_entities(seed_entity_ids)
                log.info(
                    f"[GraphTraversalRetriever] Graph traversal added "
                    f"{len(entity_docs_graph)} connected entities"
                )

            all_docs = seed_entity_docs + entity_docs_graph
            seen_keys: Set[Tuple[str, Optional[str], Optional[str], Optional[str]]] = set()
            unique_docs: List[Document] = []

            for d in all_docs:
                md = d.metadata or {}
                key = (
                    d.page_content,
                    md.get("chunk_id"),
                    md.get("entity_name"),
                    md.get("type"),
                )
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                unique_docs.append(d)

            log.info(f"[GraphTraversalRetriever] Final unique documents: {len(unique_docs)}")
            return unique_docs

        except Exception as e:
            log.error(f"[GraphTraversalRetriever] Error during graph traversal retrieval: {e}", exc_info=True)
            return []


class HybridRetriever:
    """
    Hybrid-Retriever, der kombiniert:
      - Chunk-Vector-Suche
      - Graph-Traversierung um diese Chunks (Entitäten + Nachbar-Chunks)
      - Entity-Vector-Suche (Embedding-basiert)
      - Optionale Bildsuche
    """

    def __init__(self, top_k: int = 5, include_images: bool = True):
        """
        Initialisiert den HybridRetriever.

        Args:
            top_k: Anzahl der Top-Ergebnisse für jede Retrieval-Stufe.
            include_images: Ob Bildsuche eingeschlossen werden soll.
        """
        self.top_k = top_k
        self.include_images = include_images

        self.chunk_vector = get_neo4j_vector()
        self.entity_vector = get_entity_vector()
        self.graph = get_neo4j_graph()
        self.driver: Driver = self.graph._driver

        self.image_retriever = get_img_retriever() if include_images else None
        
        if self.entity_vector is None:
            log.warning("[HybridRetriever] Entity vector store not available. Entity retrieval will be skipped.")

    async def _retrieve_chunks(self, query: str, k: int) -> List[Document]:
        """
        Ruft Chunks über Vector-Suche ab.

        Args:
            query: Die Suchanfrage.
            k: Anzahl der Top-Ergebnisse.

        Returns:
            List[Document]: Liste von abgerufenen Chunk-Dokumenten.
        """
        docs_and_scores = await self.chunk_vector.asimilarity_search_with_score(query, k=k)
        out: List[Document] = []

        for doc, score in docs_and_scores:
            md = dict(doc.metadata or {})
            md["retrieval_method"] = "hybrid"
            md["source_type"] = "chunk"
            md["type"] = "chunk"
            md["score"] = float(score)
            md.setdefault("chunk_id", md.get("chunk_id") or md.get("id"))
            md.setdefault("source_file", md.get("source_file"))

            out.append(
                Document(
                    page_content=doc.page_content,
                    metadata=md,
                )
            )

        return out

    def _entity_node_to_doc(self, node: Any, source: str) -> Document:
        """
        Konvertiert einen Entity-Knoten zu einem Document.

        Args:
            node: Der Entity-Knoten.
            source: Die Quelldatei.

        Returns:
            Document: Ein Document-Objekt mit Entity-Informationen.
        """
        props = dict(node)
        name = props.get("entity_name") or props.get("name") or ""
        kind = props.get("kind")

        lines: List[str] = []
        if name:
            if kind:
                lines.append(f"Entity: {name} ({kind})")
            else:
                lines.append(f"Entity: {name}")
        desc = props.get("description") or props.get("summary")
        if desc:
            lines.append(f"Description: {_safe_str(desc)}")

        page_content = "\n".join(lines) if lines else name

        md: Dict[str, Any] = dict(props)
        md["retrieval_method"] = "hybrid"
        md["source_type"] = "entity"
        md["type"] = "entity"
        if "score" in md:
            md.pop("score", None)
        md.setdefault("entity_name", name)
        md.setdefault("entity_kind", kind)
        md.setdefault("entity_labels", list(node.labels) if hasattr(node, "labels") else None)
        md.setdefault("entity_properties", props)
        md.setdefault("source_file", props.get("source_file") or source)

        return Document(page_content=page_content, metadata=md)

    def _chunk_node_to_doc(self, node: Any, source: str) -> Document:
        """
        Konvertiert einen Chunk-Knoten zu einem Document.

        Args:
            node: Der Chunk-Knoten.
            source: Die Quelldatei.

        Returns:
            Document: Ein Document-Objekt mit Chunk-Informationen.
        """
        props = dict(node)
        text = props.get("text") or ""
        md: Dict[str, Any] = dict(props)
        md["retrieval_method"] = "hybrid"
        md["source_type"] = "chunk"
        md["type"] = "chunk"
        if "score" in md:
            md.pop("score", None)
        md.setdefault("chunk_id", props.get("chunk_id") or props.get("id"))
        md.setdefault("source_file", props.get("source_file") or source)

        return Document(page_content=_safe_str(text), metadata=md)

    def _expand_graph_from_chunks(
        self,
        chunk_ids: List[str],
    ) -> Tuple[List[Document], List[Document]]:
        """
        Traversiert den Graphen von einer Liste von Chunk-IDs aus, um zu finden:
          - Entitäten direkt verknüpft über (:Entity)-[:FROM_CHUNK]->(:Chunk)
          - Nachbar-Entitäten verbunden über nicht-lexikalische Beziehungen
          - Zusätzliche Chunks verbunden mit diesen Nachbar-Entitäten

        Args:
            chunk_ids: Liste von Chunk-IDs als Startpunkte.

        Returns:
            Tuple[List[Document], List[Document]]: Tuple von (Entity-Dokumente, zusätzliche Chunk-Dokumente).
        """
        if not chunk_ids:
            return [], []

        entity_docs: List[Document] = []
        extra_chunk_docs: List[Document] = []

        seen_entities: Set[str] = set()
        seen_chunks: Set[str] = set(chunk_ids)  # already have these as primary chunks

        cypher = """
        MATCH (c:Chunk:__KGBuilder__)
        WHERE c.chunk_id IN $chunk_ids

        OPTIONAL MATCH (c)<-[:FROM_CHUNK]-(e:Entity:__KGBuilder__)
        OPTIONAL MATCH (e)-[r]->(e2:Entity:__KGBuilder__)
          WHERE type(r) <> 'FROM_CHUNK'
        OPTIONAL MATCH (e2)-[:FROM_CHUNK]->(c2:Chunk:__KGBuilder__)

        RETURN
          c,
          collect(DISTINCT e)  AS direct_entities,
          collect(DISTINCT e2) AS neighbour_entities,
          collect(DISTINCT c2) AS neighbour_chunks
        """

        with self.driver.session() as session:
            rows = session.run(cypher, {"chunk_ids": chunk_ids})

            for row in rows:
                c = row["c"]
                direct_entities = row["direct_entities"] or []
                neighbour_entities = row["neighbour_entities"] or []
                neighbour_chunks = row["neighbour_chunks"] or []

                source_file = dict(c).get("source_file")

                for e in list(direct_entities) + list(neighbour_entities):
                    if e is None:
                        continue
                    eid = getattr(e, "element_id", None) or getattr(e, "id", None)
                    if eid and eid in seen_entities:
                        continue
                    if eid:
                        seen_entities.add(eid)

                    entity_docs.append(self._entity_node_to_doc(e, source_file))

                for c2 in neighbour_chunks:
                    if c2 is None:
                        continue
                    props = dict(c2)
                    cid = props.get("chunk_id") or props.get("id")
                    if not cid or cid in seen_chunks:
                        continue
                    seen_chunks.add(cid)

                    extra_chunk_docs.append(self._chunk_node_to_doc(c2, source_file))

        return entity_docs, extra_chunk_docs

    async def _retrieve_entities_by_embedding(self, query: str, k: int) -> List[Document]:
        """
        Ruft Entitäten über Embedding-Suche ab.

        Args:
            query: Die Suchanfrage.
            k: Anzahl der Top-Ergebnisse.

        Returns:
            List[Document]: Liste von abgerufenen Entity-Dokumenten.
        """
        docs_and_scores = await self.entity_vector.asimilarity_search_with_score(query, k=k)
        out: List[Document] = []

        for doc, score in docs_and_scores:
            raw_md = dict(doc.metadata or {})
            md: Dict[str, Any] = dict(raw_md)
            md["retrieval_method"] = "hybrid"
            md["source_type"] = "entity"
            md["type"] = "entity"
            md["score"] = float(score)
            md.setdefault("entity_name", raw_md.get("entity_name") or raw_md.get("name"))
            md.setdefault("entity_kind", raw_md.get("kind"))
            md.setdefault("entity_labels", raw_md.get("labels"))
            md.setdefault("entity_properties", raw_md)
            out.append(Document(page_content=doc.page_content, metadata=md))

        return out

    async def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        include_images: Optional[bool] = None,
    ) -> List[Document]:
        """
        Führt eine Hybrid-Retrieval durch, die mehrere Strategien kombiniert.

        Args:
            query: Die Suchanfrage.
            top_k: Anzahl der Top-Ergebnisse (überschreibt self.top_k falls angegeben).
            include_images: Ob Bilder eingeschlossen werden sollen (überschreibt self.include_images falls angegeben).

        Returns:
            List[Document]: Liste von abgerufenen Dokumenten (dedupliziert).
        """
        k = top_k or self.top_k
        use_images = include_images if include_images is not None else self.include_images

        try:
            log.info(f"[HybridRetriever] Starting hybrid retrieval for: {query[:100]}...")

            chunk_docs = await self._retrieve_chunks(query, k)
            chunk_ids = [
                d.metadata.get("chunk_id")
                for d in chunk_docs
                if isinstance(d.metadata, dict) and d.metadata.get("chunk_id")
            ]
            log.info(f"[HybridRetriever] Retrieved {len(chunk_docs)} chunks")

            entity_docs_graph: List[Document] = []
            extra_chunk_docs: List[Document] = []
            if chunk_ids:
                entity_docs_graph, extra_chunk_docs = self._expand_graph_from_chunks(chunk_ids)
                log.info(
                    f"[HybridRetriever] Graph expansion added "
                    f"{len(entity_docs_graph)} entities and {len(extra_chunk_docs)} extra chunks"
                )

            entity_docs_embed: List[Document] = []
            if self.entity_vector is not None:
                entity_docs_embed = await self._retrieve_entities_by_embedding(query, k)
                log.info(f"[HybridRetriever] Entity embedding search added {len(entity_docs_embed)} entities")
            else:
                log.info("[HybridRetriever] Skipping entity embedding search (entity vector store not available)")

            image_docs: List[Document] = []
            if use_images and self.image_retriever is not None:
                try:
                    raw_images = await self.image_retriever.ainvoke(query)
                    for img_doc in raw_images:
                        md = dict(img_doc.metadata or {})
                        md["retrieval_method"] = "hybrid"
                        md["source_type"] = "image"
                        md["type"] = "image"
                        image_docs.append(Document(page_content=img_doc.page_content, metadata=md))
                    log.info(f"[HybridRetriever] Added {len(image_docs)} image documents")
                except Exception as img_err:
                    log.warning(f"[HybridRetriever] Image retrieval failed: {img_err}")

            all_docs = chunk_docs + extra_chunk_docs + entity_docs_graph + entity_docs_embed + image_docs
            seen_keys: Set[Tuple[str, Optional[str], Optional[str], Optional[str]]] = set()
            unique_docs: List[Document] = []

            for d in all_docs:
                md = d.metadata or {}
                key = (
                    d.page_content,
                    md.get("chunk_id"),
                    md.get("entity_name"),
                    md.get("type"),
                )
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                unique_docs.append(d)

            log.info(f"[HybridRetriever] Final unique documents: {len(unique_docs)}")
            return unique_docs

        except Exception as e:
            log.error(f"[HybridRetriever] Error during hybrid retrieval: {e}", exc_info=True)
            return []


def get_vector_retriever(top_k: int = 5) -> VectorRetriever:
    """
    Ruft einen Chunk-Vector-Retriever ab.

    Args:
        top_k: Anzahl der Top-Ergebnisse.

    Returns:
        VectorRetriever: Eine VectorRetriever-Instanz.
    """
    return VectorRetriever(top_k=top_k)


def get_graph_retriever(top_k: int = 10) -> GraphTraversalRetriever:
    """
    Ruft einen reinen Graph-Traversierungs-Retriever ab, der:
      - Seed-Entitäten über Entity-Vector-Suche findet
      - Von diesen Entitäten zu verbundenen Entitäten über Graph-Beziehungen traversiert
      - NUR Entitäten und ihre Beziehungen zurückgibt (keine Chunks)
      - Sich auf Graph-Struktur statt Text-Inhalt konzentriert

    Args:
        top_k: Anzahl der Top-Ergebnisse für Seed-Entity-Suche.

    Returns:
        GraphTraversalRetriever: Eine GraphTraversalRetriever-Instanz.
    """
    return GraphTraversalRetriever(top_k=top_k)


def get_hybrid_retriever(top_k: int = 5, include_images: bool = True) -> HybridRetriever:
    """
    Ruft einen Hybrid-Retriever ab, der Chunks, Entitäten und Bilder kombiniert.

    Args:
        top_k: Anzahl der Top-Ergebnisse für jede Retrieval-Stufe.
        include_images: Ob Bildsuche eingeschlossen werden soll.

    Returns:
        HybridRetriever: Eine HybridRetriever-Instanz.
    """
    return HybridRetriever(top_k=top_k, include_images=include_images)

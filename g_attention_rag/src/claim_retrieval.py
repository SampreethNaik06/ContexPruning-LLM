"""Claim deduplication and original-source evidence attachment."""

from __future__ import annotations

import re
from typing import Any

import networkx as nx

from .path_traversal import PathRAGTraverser
from .financial_context import (
    COMPANIES, financial_document_scope, filter_period_entity_anchors,
    page_mentions_report_period, report_period_from_source,
)
from .traversal_types import (
    claim_dedup_key,
    match_nodes,
    normalize_token,
    relation_matches,
    token_set,
)


_QUERY_FILLER = {
    "a", "an", "and", "are", "as", "at", "by", "did", "do", "does",
    "for", "from", "in", "is", "it", "of", "on", "or", "the", "to",
    "was", "were", "what", "when", "where", "which", "who", "why", "with",
}

_FINANCIAL_QUERY_FILLER = _QUERY_FILLER | {
    "company", "consolidated", "standalone", "financial", "result", "results",
    "quarter", "quarters", "ended", "ending", "year", "years", "fy", "fiscal",
    "million", "mn", "crore", "crores", "billion", "rs", "inr", "rupees",
    "what", "was", "were", "how", "much", "many", "for", "of", "in", "the",
    "quarterly", "annual", "consolidate", "consolidation", "financials",
} | {
    word
    for details in COMPANIES.values()
    for alias in details["aliases"]
    for word in normalize_token(alias).split()
}


def _financial_page_evidence(
    state: dict[str, Any],
    document_ids: set[str],
    scope_context: dict[str, Any],
    query_text: str,
    relation_anchors: list[str] | None,
    top_k: int,
) -> list[dict[str, Any]]:
    """Rank whole OCR pages so financial table labels and values stay together."""
    metric_terms = {
        term
        for phrase in [*(relation_anchors or []), query_text]
        for term in token_set(normalize_token(phrase))
        if term not in _FINANCIAL_QUERY_FILLER
        and not term.isdigit()
        and not re.fullmatch(r"20\d{2}", term)
    }
    if not metric_terms:
        return []

    page_pattern = re.compile(r"(?=\[Page\s+(\d+)\])", re.IGNORECASE)
    number_pattern = re.compile(r"(?<!\w)(?:\d{1,3}(?:[, ]\d{3})+|\d+)(?:\.\d+)?(?!\w)")
    candidates: list[tuple[float, dict[str, Any]]] = []
    documents = state.get("documents", {})
    primary_document_ids = scope_context.get("primary_document_ids", set())
    period = scope_context.get("period")
    for document_id in document_ids:
        document = documents.get(document_id, {})
        source_name = document.get("source_name")
        text = document.get("text", "")
        if not source_name or not text:
            continue

        page_matches = list(page_pattern.finditer(text))
        if not page_matches:
            page_units = [(None, text)]
        else:
            page_units = []
            for index, match in enumerate(page_matches):
                end = page_matches[index + 1].start() if index + 1 < len(page_matches) else len(text)
                page_units.append((int(match.group(1)), text[match.start():end].strip()))

        for page_number, page_text in page_units:
            is_primary = document_id in primary_document_ids
            if not is_primary and not page_mentions_report_period(page_text, period):
                continue
            words = token_set(page_text)
            matched_metrics = {
                term for term in metric_terms
                if term in words
                or any(word.startswith(term) and len(term) >= 4 for word in words)
            }
            if not matched_metrics:
                continue
            numeric_count = len(number_pattern.findall(page_text))
            formatted_amount_count = len(re.findall(
                r"(?<!\w)\d{1,3},\d{3}\.\d{2}(?!\w)", page_text,
            ))
            table_cues = sum(
                cue in page_text.casefold()
                for cue in (
                    "revenue from operations", "total income", "particulars",
                    "statement of", "year ended", "quarter ended",
                )
            )
            score = (
                8.0 * len(matched_metrics)
                + min(numeric_count, 40) * 0.15
                + table_cues * 1.5
                + (4.0 if is_primary else 0.0)
                + min(formatted_amount_count, 40) * 0.02
            )
            if not is_primary:
                source_period = report_period_from_source(source_name)
                if source_period and period:
                    distance = (
                        (source_period[0] - period[0]) * 4
                        + source_period[1] - period[1]
                    )
                    score += max(0, 4 - distance) * 0.2
            if "independent auditor" in page_text.casefold() and not matched_metrics:
                score -= 8.0
            candidates.append((score, {
                "document_id": document_id,
                "source_name": source_name,
                "page": page_number,
                "chunk_id": None,
                "chunk_index": None,
                "score": round(score, 3),
                "matched_entities": [],
                "matched_relations": sorted(matched_metrics),
                "image_assets": document.get("image_assets", []),
                "text": page_text,
            }))

    candidates.sort(
        key=lambda item: (item[0], -int(item[1].get("page") or 0)),
        reverse=True,
    )
    if primary_document_ids:
        primary = [item for item in candidates if item[1]["document_id"] in primary_document_ids]
        comparative = [
            item for item in candidates
            if item[1]["document_id"] not in primary_document_ids
        ]
        if primary and comparative and top_k > 1:
            return [
                *(record for _, record in primary[:top_k - 1]),
                comparative[0][1],
            ]
    return [record for _, record in candidates[:top_k]]


def retrieve_evidence_chunks(
    state: dict[str, Any],
    entity_anchors: list[str],
    relation_anchors: list[str] | None = None,
    top_k: int = 5,
    query_text: str | None = None,
) -> list[dict[str, Any]]:
    """Find original chunks that contain both query entities and relation terms.

    This evidence path complements SVO claims for tables and OCR text, where row
    labels and values may be present in the source chunk without forming a clean
    subject-verb-object claim.
    """
    chunks = state.get("chunks", {})
    documents = state.get("documents", {})
    if query_text:
        scoped_document_ids, context = financial_document_scope(state, query_text)
        if context["company_key"] or context["period"]:
            return _financial_page_evidence(
                state, scoped_document_ids, context, query_text,
                relation_anchors, top_k,
            )

    entity_terms = [
        (anchor, token_set(normalize_token(anchor)) - _QUERY_FILLER)
        for anchor in entity_anchors
    ]
    entity_terms = [(anchor, terms) for anchor, terms in entity_terms if terms]
    relation_terms = {
        term
        for anchor in (relation_anchors or [])
        for term in token_set(normalize_token(anchor)) - _QUERY_FILLER
    }
    if not entity_terms or not relation_terms:
        return []

    chunks_by_document: dict[str, dict[int, dict[str, Any]]] = {}
    for chunk in chunks.values():
        chunks_by_document.setdefault(chunk.get("document_id", ""), {})[
            int(chunk.get("index", 0))
        ] = chunk

    ranked: list[tuple[float, dict[str, Any]]] = []
    for chunk in chunks.values():
        text = chunk.get("text", "")
        document_id = chunk.get("document_id", "")
        chunk_index = int(chunk.get("index", 0))
        context = chunks_by_document.get(document_id, {})
        doc_name = documents.get(document_id, {}).get("source_name", "").replace("_", " ")
        search_text = doc_name + "\n" + "\n".join(
            context[index].get("text", "")
            for index in (chunk_index - 1, chunk_index, chunk_index + 1)
            if index in context
        )
        words = token_set(search_text)
        matched_entities = [
            anchor for anchor, terms in entity_terms if terms.issubset(words)
        ]
        matched_relations = {
            query_term
            for query_term in relation_terms
            if any(
                word == query_term
                or word.startswith(query_term)
                or query_term.startswith(word)
                for word in words
            )
        }
        if len(matched_entities) != len(entity_terms) or not matched_relations:
            continue

        score = 3.0 * len(matched_entities) + len(matched_relations)
        doc = documents.get(chunk.get("document_id"), {})
        ranked.append((score, {
            "document_id": chunk.get("document_id"),
            "source_name": doc.get("source_name"),
            "chunk_id": chunk.get("chunk_id"),
            "chunk_index": chunk.get("index"),
            "start_char": chunk.get("start_char"),
            "end_char": chunk.get("end_char"),
            "score": score,
            "matched_entities": matched_entities,
            "matched_relations": sorted(matched_relations),
            "image_assets": doc.get("image_assets", []),
            "text": text,
        }))

    ranked.sort(
        key=lambda item: (item[0], -int(item[1].get("chunk_index") or 0)),
        reverse=True,
    )
    evidence: list[dict[str, Any]] = []
    covered_chunks: set[tuple[str, int]] = set()
    for _, record in ranked:
        document_id = record.get("document_id", "")
        chunk_index = int(record.get("chunk_index") or 0)
        if (document_id, chunk_index) in covered_chunks:
            continue
        context = chunks_by_document.get(document_id, {})
        adjacent = [
            context[index]
            for index in (chunk_index - 1, chunk_index, chunk_index + 1)
            if index in context
        ]
        covered_chunks.update((document_id, int(item.get("index", 0))) for item in adjacent)
        record["context_chunks"] = [
            {"chunk_index": item.get("index"), "text": item.get("text", "")}
            for item in adjacent
        ]
        record["text"] = "\n\n".join(item.get("text", "") for item in adjacent)
        evidence.append(record)
        if len(evidence) >= top_k:
            break
    return evidence


def _claims_for_node(
    graph: nx.MultiDiGraph,
    node_id: str,
    claims_store: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Resolve compact claim IDs, while accepting legacy full claims on nodes."""
    node = graph.nodes[node_id]
    claim_ids = node.get("claim_ids", ())
    if claims_store and claim_ids:
        return [claims_store[cid] for cid in claim_ids if cid in claims_store]
    return node.get("claims", [])


def retrieve_claims(
    state_or_graph: dict[str, Any] | nx.MultiDiGraph,
    entity_anchors: list[str],
    relation_anchors: list[str] | None = None,
    alpha: float = 0.8,
    theta: float = 0.05,
    max_hops: int = 3,
    top_k: int = 15,
    cutoff: float = 0.65,
) -> list[dict[str, Any]]:
    """PathRAG path traversal that retrieves factual claims only and drops duplicate claims.

    Args:
        state_or_graph: Graph state dict (from build_graph) or nx.MultiDiGraph.
        entity_anchors: Query entity keywords/anchors to seed traversal.
        relation_anchors: Optional query relation tokens for flow weighting.
        alpha: Information flow decay rate (PathRAG default 0.8).
        theta: Early-stopping pruning threshold (PathRAG default 0.05).
        max_hops: Maximum path hops between query entity endpoints (default 3).
        top_k: Top K reliable relational paths to extract claims from (default 15).
        cutoff: Fuzzy matching cutoff for matching entity anchors to nodes.

    Returns:
        List of distinct, deduplicated factual claims sorted by path reliability.
    """
    if isinstance(state_or_graph, dict):
        graph = state_or_graph["graph"]
        claims_store = state_or_graph.get("claims", {})
    else:
        graph = state_or_graph
        claims_store = {}

    matches = match_nodes(graph, entity_anchors, cutoff=cutoff)
    if not matches and relation_anchors:
        matches = match_nodes(graph, relation_anchors, cutoff=cutoff)
    matched_node_ids = [m["node_id"] for m in matches]

    if not matched_node_ids:
        return []


    traverser = PathRAGTraverser(
        alpha=alpha,
        theta=theta,
        max_hops=max_hops,
        top_k=top_k,
    )

    paths = traverser.retrieve_paths(graph, matched_node_ids, relation_anchors)
    claims, _ = traverser.extract_and_deduplicate_claims(paths, claims_store, graph=graph)

    # Direct 1-hop fallback: if no multi-hop paths formed (e.g. 1 node or disjoint entities),
    # collect the direct factual claims from the matched nodes directly.
    if not claims:
        seen_facts: dict[str, dict[str, Any]] = {}
        for node_id in matched_node_ids:
            node_claims = _claims_for_node(graph, node_id, claims_store)
            for c in node_claims:
                cid = c.get("claim_id")
                if not cid:
                    continue
                matches_relation = relation_anchors and relation_matches(
                    c.get("relation", ""), relation_anchors
                )
                rel_bonus = 0.5 if matches_relation else 0.0
                dedup_key = claim_dedup_key(c, cid)

                if dedup_key in seen_facts:
                    existing = seen_facts[dedup_key]
                    existing["path_count"] += 1
                    existing.setdefault("occurrences", []).append({
                        "claim_id": cid,
                        "negated": bool(c.get("negated", False)),
                        "document_id": c.get("document_id"),
                        "sentence_span": c.get("sentence_span"),
                        "supporting_text": c.get("supporting_text"),
                    })
                    if rel_bonus > existing.get("relation_bonus", 0.0):
                        existing["relation_bonus"] = rel_bonus
                else:
                    rec = dict(c)
                    rec["path_reliability"] = 1.0
                    rec["relation_bonus"] = rel_bonus
                    rec["path_count"] = 1
                    rec["best_path_rank"] = 1
                    rec["occurrences"] = [{
                        "claim_id": cid,
                        "negated": bool(c.get("negated", False)),
                        "document_id": c.get("document_id"),
                        "sentence_span": c.get("sentence_span"),
                        "supporting_text": c.get("supporting_text"),
                    }]
                    seen_facts[dedup_key] = rec
        claims = list(seen_facts.values())
        claims.sort(
            key=lambda c: (c.get("relation_bonus", 0.0), float(c.get("confidence", 0.0))),
            reverse=True,
        )



    claims, _ = attach_source_evidence(claims, state_or_graph)
    return claims

def attach_source_evidence(
    claims: list[dict[str, Any]],
    state_or_graph: dict[str, Any] | nx.MultiDiGraph,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Attach exact stored source chunks to retrieved claims and deduplicate sources.

    Claim traversal may merge repeated facts while retaining their source occurrences.
    This adds the original document/chunk text for each occurrence without copying full
    documents into every claim.
    """
    if not isinstance(state_or_graph, dict):
        return claims, []

    documents = state_or_graph.get("documents", {})
    chunks = state_or_graph.get("chunks", {})
    claims_store = state_or_graph.get("claims", {})
    sources_by_id: dict[str, dict[str, Any]] = {}

    for claim in claims:
        occurrences = claim.get("occurrences") or [{
            "claim_id": claim.get("claim_id"),
            "document_id": claim.get("document_id"),
            "chunk_id": claim.get("chunk_id"),
            "sentence_span": claim.get("sentence_span"),
            "supporting_text": claim.get("supporting_text"),
        }]
        evidence: list[dict[str, Any]] = []
        seen_occurrences: set[tuple[Any, ...]] = set()

        for occurrence in occurrences:
            occurrence_claim = claims_store.get(occurrence.get("claim_id"), {})
            document_id = occurrence.get("document_id") or occurrence_claim.get("document_id")
            chunk_id = occurrence.get("chunk_id") or occurrence_claim.get("chunk_id")
            chunk = chunks.get(chunk_id, {})
            document = documents.get(document_id, {})
            if not chunk and not document:
                continue

            sentence_span = occurrence.get("sentence_span") or occurrence_claim.get("sentence_span")
            occurrence_key = (
                occurrence.get("claim_id"),
                document_id,
                chunk_id,
                tuple(sentence_span or []),
            )
            if occurrence_key in seen_occurrences:
                continue
            seen_occurrences.add(occurrence_key)

            source_text = chunk.get("text") or document.get("text")
            source = {
                "claim_id": occurrence.get("claim_id") or occurrence_claim.get("claim_id"),
                "document_id": document_id,
                "source_name": document.get("source_name"),
                "chunk_id": chunk_id,
                "chunk_index": chunk.get("index"),
                "start_char": chunk.get("start_char"),
                "end_char": chunk.get("end_char"),
                "sentence_span": sentence_span,
                "supporting_text": occurrence.get("supporting_text")
                or occurrence_claim.get("supporting_text"),
                "negated": occurrence_claim.get("negated", claim.get("negated", False)),
                "source_text": source_text,
                "image_assets": document.get("image_assets", []),
            }
            evidence.append(source)

            source_key = chunk_id or document_id
            if source_key and source_text is not None:
                sources_by_id.setdefault(source_key, {
                    "document_id": document_id,
                    "source_name": document.get("source_name"),
                    "chunk_id": chunk_id,
                    "chunk_index": chunk.get("index"),
                    "start_char": chunk.get("start_char"),
                    "end_char": chunk.get("end_char"),
                    "image_assets": document.get("image_assets", []),
                    "text": source_text,
                })

        claim["evidence"] = evidence

    return claims, list(sources_by_id.values())

def retrieve_with_traversal_details(
    state_or_graph: dict[str, Any] | nx.MultiDiGraph,
    entity_anchors: list[str],
    relation_anchors: list[str] | None = None,
    alpha: float = 0.8,
    theta: float = 0.05,
    max_hops: int = 3,
    top_k: int = 15,
    cutoff: float = 0.65,
    query_text: str | None = None,
) -> dict[str, Any]:
    """Retrieve deduplicated claims along with full PathRAG traversal diagnostics.

    Returns a dict with:
        - "claims": deduplicated claims list (claims only)
        - "sources": unique original source chunks referenced by those claims
        - "paths": top-K relational paths with reliability scores S(P)
        - "matched_nodes": matched query entities
        - "stats": traversal statistics (paths_found, duplicates_dropped, etc.)
    """
    if isinstance(state_or_graph, dict):
        graph = state_or_graph["graph"]
        claims_store = state_or_graph.get("claims", {})
    else:
        graph = state_or_graph
        claims_store = {}

    financial_scope_ids: set[str] | None = None
    financial_context: dict[str, Any] = {}
    if isinstance(state_or_graph, dict) and query_text:
        scoped_ids, financial_context = financial_document_scope(
            state_or_graph, query_text,
        )
        if financial_context["company_key"] or financial_context["period"]:
            financial_scope_ids = scoped_ids
            entity_anchors = filter_period_entity_anchors(entity_anchors)

    matches = match_nodes(graph, entity_anchors, cutoff=cutoff)
    if not matches and relation_anchors and financial_scope_ids is None:
        matches = match_nodes(graph, relation_anchors, cutoff=cutoff)
    matched_node_ids = [m["node_id"] for m in matches]


    traverser = PathRAGTraverser(
        alpha=alpha,
        theta=theta,
        max_hops=max_hops,
        top_k=top_k,
    )

    paths = traverser.retrieve_paths(graph, matched_node_ids, relation_anchors)
    claims, duplicates_dropped = traverser.extract_and_deduplicate_claims(
        paths, claims_store, graph=graph
    )

    if not claims:
        seen_facts: dict[str, dict[str, Any]] = {}
        for node_id in matched_node_ids:
            node_claims = _claims_for_node(graph, node_id, claims_store)
            for c in node_claims:
                cid = c.get("claim_id")
                if not cid:
                    continue
                matches_relation = relation_anchors and relation_matches(
                    c.get("relation", ""), relation_anchors
                )
                rel_bonus = 0.5 if matches_relation else 0.0
                dedup_key = claim_dedup_key(c, cid)

                if dedup_key in seen_facts:
                    duplicates_dropped += 1
                    existing = seen_facts[dedup_key]
                    existing["path_count"] += 1
                    existing.setdefault("occurrences", []).append({
                        "claim_id": cid,
                        "negated": bool(c.get("negated", False)),
                        "document_id": c.get("document_id"),
                        "sentence_span": c.get("sentence_span"),
                        "supporting_text": c.get("supporting_text"),
                    })
                    if rel_bonus > existing.get("relation_bonus", 0.0):
                        existing["relation_bonus"] = rel_bonus
                    if float(c.get("confidence", 0.0)) > float(existing.get("confidence", 0.0)):
                        existing["confidence"] = c.get("confidence")
                        existing["supporting_text"] = c.get("supporting_text")
                        existing["sentence_span"] = c.get("sentence_span")
                else:
                    rec = dict(c)
                    rec["path_reliability"] = 1.0
                    rec["relation_bonus"] = rel_bonus
                    rec["path_count"] = 1
                    rec["best_path_rank"] = 1
                    rec["occurrences"] = [{
                        "claim_id": cid,
                        "negated": bool(c.get("negated", False)),
                        "document_id": c.get("document_id"),
                        "sentence_span": c.get("sentence_span"),
                        "supporting_text": c.get("supporting_text"),
                    }]
                    seen_facts[dedup_key] = rec
        claims = list(seen_facts.values())
        claims.sort(
            key=lambda c: (c.get("relation_bonus", 0.0), float(c.get("confidence", 0.0))),
            reverse=True,
        )




    claims, sources = attach_source_evidence(claims, state_or_graph)
    if financial_scope_ids is not None:
        filtered_claims = []
        for claim in claims:
            evidence = [
                item for item in claim.get("evidence", [])
                if item.get("document_id") in financial_scope_ids
            ]
            if evidence:
                claim["evidence"] = evidence
                filtered_claims.append(claim)
        claims = filtered_claims
        sources = [
            source for source in sources
            if source.get("document_id") in financial_scope_ids
        ]

    evidence_chunks = (
        retrieve_evidence_chunks(
            state_or_graph, entity_anchors, relation_anchors,
            query_text=query_text,
        )
        if isinstance(state_or_graph, dict)
        else []
    )

    return {
        "matched_nodes": matches,
        "paths": [p.to_dict() for p in paths],
        "claims": claims,
        "sources": sources,
        "evidence_chunks": evidence_chunks,
        "stats": {
            "entity_anchors_count": len(entity_anchors),
            "matched_nodes_count": len(matches),
            "paths_explored": len(paths),
            "claims_extracted": len(claims),
            "duplicates_dropped": duplicates_dropped,
            "alpha": alpha,
            "theta": theta,
            "max_hops": max_hops,
            "financial_company": financial_context.get("company_key"),
            "financial_period": financial_context.get("period"),
        },
    }

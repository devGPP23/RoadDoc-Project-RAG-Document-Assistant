import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.db import UserContext, db_session
from app.pdf_processor import extract_query_clauses

STOPWORDS = {
    "the", "is", "are", "was", "were", "a", "an", "of", "to", "in", "for", "on", "at",
    "by", "with", "from", "as", "it", "this", "that", "these", "those", "be", "or",
    "and", "not", "do", "does", "did", "what", "which", "who", "when", "where", "how",
    "can", "could", "should", "would", "will", "about", "tell", "me", "say", "says",
    "explain", "give", "show", "under", "per", "any", "all", "have", "has", "had",
}


@dataclass
class RetrievedPassage:
    chunk_id: int
    doc_id: int
    doc_title: str
    doc_type: str
    package: str
    date_of_issue: str
    effective_date: str
    page_number: int
    chunk_type: str
    clause_numbers: List[str]
    content: str
    score: float
    amends_doc_id: Optional[int] = None
    amends_clause: Optional[str] = None
    amended_by: List[dict] = field(default_factory=list)
    is_latest_amendment: bool = False
    is_superseded: bool = False
    coverage: float = 1.0  # share of the question (weighted by word rarity) found in this passage

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "doc_title": self.doc_title,
            "doc_type": self.doc_type,
            "package": self.package,
            "date_of_issue": self.date_of_issue,
            "effective_date": self.effective_date,
            "page_number": self.page_number,
            "chunk_type": self.chunk_type,
            "clause_numbers": self.clause_numbers,
            "content": self.content,
            "score": round(float(self.score), 4),
            "coverage": round(float(self.coverage), 3),
            "amends_doc_id": self.amends_doc_id,
            "amends_clause": self.amends_clause,
            "amended_by": self.amended_by,
            "is_latest_amendment": self.is_latest_amendment,
            "is_superseded": self.is_superseded,
        }


def rewrite_followup_query(query: str, history: List[dict]) -> str:
    """Expand short follow-up questions like 'and for DBM?' using the previous user turn."""
    q = query.strip()
    if not history:
        return q

    words = re.findall(r"[A-Za-z0-9.+-]+", q)
    followup_starters = ("and ", "what about", "how about", "for ", "also ", "same for", "in case of")
    is_short_followup = len(words) <= 6 or q.lower().startswith(followup_starters)
    if not is_short_followup:
        return q

    # Find the most recent user message
    prev_user = ""
    for msg in reversed(history):
        if msg.get("role") == "user" and msg.get("content"):
            prev_user = msg["content"].strip()
            break
    if not prev_user:
        return q

    # Keep topic terms from previous turn, dropping road layer names if the new query names a different layer
    layers = {"embankment", "subgrade", "gsb", "wmm", "dbm", "bc"}
    new_lower = {w.lower() for w in words}
    new_has_layer = bool(layers & new_lower)

    prev_tokens = re.findall(r"[A-Za-z0-9.+-]+", prev_user)
    kept = []
    for tok in prev_tokens:
        tl = tok.lower()
        if tl in STOPWORDS:
            continue
        if new_has_layer and tl in layers:
            continue
        if tl not in new_lower:
            kept.append(tok)

    if not kept:
        return q
    return f"{' '.join(kept[:8])} {q}"


def _build_access_filter(
    user: UserContext,
    as_on_date: Optional[str] = None,
    alias: str = "d",
) -> Tuple[str, List]:
    """Build SQL WHERE clause enforcing active status, package access, and optional 'as on' date."""
    clauses = [f"{alias}.is_active = 1", f"{alias}.status = 'ready'"]
    params: List = []

    allowed = user.allowed_packages()
    if allowed is not None:
        placeholders = ",".join("?" for _ in allowed)
        clauses.append(f"{alias}.package IN ({placeholders})")
        params.extend(allowed)

    if as_on_date:
        clauses.append(f"{alias}.effective_date <= ?")
        params.append(as_on_date)

    return " AND ".join(clauses), params


def _fts_query_tokens(query: str) -> str:
    tokens = re.findall(r"[A-Za-z0-9]+(?:\.[0-9]+)*", query.lower())
    useful = [t for t in tokens if t not in STOPWORDS and len(t) > 1]
    if not useful:
        useful = [t for t in tokens if len(t) > 1]
    if not useful:
        return ""
    # Quote each token so punctuation like dots in clause numbers doesn't break FTS5 syntax
    return " OR ".join(f'"{t}"' for t in useful[:12])


def _row_to_passage(row, score: float) -> RetrievedPassage:
    return RetrievedPassage(
        chunk_id=row["chunk_id"],
        doc_id=row["doc_id"],
        doc_title=row["title"],
        doc_type=row["doc_type"],
        package=row["package"],
        date_of_issue=row["date_of_issue"],
        effective_date=row["effective_date"],
        page_number=row["page_number"],
        chunk_type=row["chunk_type"],
        clause_numbers=json.loads(row["clause_numbers"] or "[]"),
        content=row["content"],
        score=score,
        amends_doc_id=row["amends_doc_id"],
        amends_clause=row["amends_clause"],
    )


def retrieve_passages(
    query: str,
    user: UserContext,
    top_k: int = 5,
    as_on_date: Optional[str] = None,
    history: Optional[List[dict]] = None,
    db_path: Optional[Path] = None,
) -> Tuple[List[RetrievedPassage], str]:
    """
    Hybrid access-controlled retrieval:
    1. Filter documents in SQL by user's allowed packages, active flag, and as_on_date.
    2. Combine FTS5 BM25 + TF-IDF cosine similarity + exact clause number boost.
    3. Automatically link amending circulars with their base clauses so latest rule wins.
    """
    effective_query = rewrite_followup_query(query, history or [])
    query_clauses = extract_query_clauses(effective_query)

    where_sql, params = _build_access_filter(user, as_on_date=as_on_date, alias="d")

    with db_session(db_path) as conn:
        # 1. Fetch all accessible active chunks (hard access control boundary in SQL)
        rows = conn.execute(
            f"""
            SELECT
                c.id AS chunk_id, c.doc_id, c.page_number, c.chunk_type,
                c.clause_numbers, c.content,
                d.title, d.doc_type, d.package, d.date_of_issue, d.effective_date,
                d.amends_doc_id, d.amends_clause
            FROM chunks c
            JOIN documents d ON c.doc_id = d.id
            WHERE {where_sql}
            """,
            params,
        ).fetchall()

        if not rows:
            return [], effective_query

        # 2. FTS5 BM25 scores (also filtered to the exact same accessible doc set)
        fts_scores: Dict[int, float] = {}
        fts_expr = _fts_query_tokens(effective_query)
        if fts_expr:
            try:
                fts_rows = conn.execute(
                    f"""
                    SELECT f.chunk_id, bm25(chunks_fts) AS rank
                    FROM chunks_fts f
                    JOIN documents d ON f.doc_id = d.id
                    WHERE chunks_fts MATCH ? AND {where_sql}
                    ORDER BY rank
                    LIMIT 40
                    """,
                    [fts_expr, *params],
                ).fetchall()
                if fts_rows:
                    # bm25() in SQLite returns negative values (more negative = better match)
                    raw = {r["chunk_id"]: -float(r["rank"]) for r in fts_rows}
                    max_v = max(raw.values()) or 1.0
                    fts_scores = {cid: max(0.0, v / max_v) for cid, v in raw.items()}
            except Exception:
                fts_scores = {}

        # 3. Vector similarity via TF-IDF (word bigrams) over accessible chunks only
        corpus = [f"{r['title']} {r['content']}" for r in rows]
        vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
        try:
            matrix = vec.fit_transform(corpus)
            q_vec = vec.transform([effective_query])
            cos_scores = cosine_similarity(q_vec, matrix).flatten()
        except ValueError:
            vec = None
            cos_scores = np.zeros(len(rows), dtype=float)

        # 4. Combine scores with exact clause boost
        scored: List[RetrievedPassage] = []
        q_lower = effective_query.lower()
        for idx, row in enumerate(rows):
            cid = row["chunk_id"]
            bm25_s = fts_scores.get(cid, 0.0)
            cos_s = float(cos_scores[idx])
            score = 0.55 * cos_s + 0.45 * bm25_s

            row_clauses = json.loads(row["clause_numbers"] or "[]")
            # Strong boost when user asks for a specific clause number (Variant A)
            if query_clauses:
                if any(qc in row_clauses for qc in query_clauses):
                    score += 0.75
                if row["amends_clause"] and row["amends_clause"] in query_clauses:
                    score += 0.85

            # Slight boost if query mentions a table/frequency and chunk is a table
            if row["chunk_type"] == "table" and any(
                w in q_lower for w in ("table", "frequency", "test", "limit", "requirement", "layer")
            ):
                score += 0.12

            scored.append(_row_to_passage(row, score))

        scored.sort(key=lambda p: p.score, reverse=True)
        top_passages = scored[:top_k]

        # 5. Amendment linking: ensure circulars and their target base clauses travel together
        top_passages = _attach_amendments(conn, top_passages, user, as_on_date, top_k=top_k)

    if vec is not None:
        _score_coverage(top_passages, effective_query, vec)

    return top_passages, effective_query


# Words that show up in questions but say nothing about the topic
GENERIC_QUERY_WORDS = {
    "need", "needed", "required", "require", "requirement", "allowed", "permitted", "mean", "means",
    "according", "mentioned", "specified", "given", "used", "use", "current", "latest", "new",
    "old", "rule", "rules", "say", "says", "clause", "document", "documents", "project",
}


def _score_coverage(passages: List[RetrievedPassage], query: str, vec: TfidfVectorizer) -> None:
    """
    How much of the question each passage actually contains, weighted by how rare each word is.
    "Salary of the project director" matches a clause mentioning the Project Director,
    but "salary" (the word that matters) is missing, so coverage stays low.
    """
    vocab, idf = vec.vocabulary_, vec.idf_
    max_idf = float(idf.max())
    terms = [t for t in vec.build_analyzer()(query) if " " not in t and t not in GENERIC_QUERY_WORDS]
    weights = {t: float(idf[vocab[t]]) if t in vocab else max_idf for t in dict.fromkeys(terms)}
    total = sum(weights.values())
    if not total:
        return

    for p in passages:
        raw_text = f"{p.doc_title} {p.content}".lower()
        words = set(re.findall(r"\w\w+", raw_text))
        stems = {w[:5] for w in words}  # crude stemming: "cubes" ~ "cube", "curing" ~ "cured"
        has_pct = "%" in raw_text
        hit = sum(
            w for t, w in weights.items()
            if t in words or t[:5] in stems or (has_pct and t in ("percent", "percentage"))
        )
        p.coverage = hit / total


def _attach_amendments(
    conn,
    passages: List[RetrievedPassage],
    user: UserContext,
    as_on_date: Optional[str],
    top_k: int,
) -> List[RetrievedPassage]:
    """
    Link base clauses with their amending circulars (still enforcing user access & as_on_date).
    If a circular amends a retrieved clause, pull in the circular and mark it as latest.
    If a circular was retrieved directly, also pull in the base clause so both are cited.
    """
    where_sql, params = _build_access_filter(user, as_on_date=as_on_date, alias="d")

    # Fetch all active, accessible circulars that amend something
    circular_rows = conn.execute(
        f"""
        SELECT d.id, d.title, d.date_of_issue, d.effective_date, d.amends_doc_id, d.amends_clause
        FROM documents d
        WHERE {where_sql}
          AND d.doc_type = 'circular'
          AND d.amends_doc_id IS NOT NULL
          AND d.amends_clause IS NOT NULL
        ORDER BY d.effective_date DESC, d.date_of_issue DESC, d.id DESC
        """,
        params,
    ).fetchall()

    if not circular_rows:
        return passages

    # Group circulars by (amends_doc_id, amends_clause), sorted newest effective_date first
    amend_map: Dict[Tuple[int, str], List[dict]] = {}
    for c in circular_rows:
        key = (c["amends_doc_id"], c["amends_clause"].strip())
        amend_map.setdefault(key, []).append(dict(c))

    by_chunk_id: Dict[int, RetrievedPassage] = {p.chunk_id: p for p in passages}
    extras: List[RetrievedPassage] = []

    # Helper to load chunks for a specific doc (optionally matching a clause)
    def fetch_doc_chunks(doc_id: int, clause: Optional[str] = None) -> List[RetrievedPassage]:
        c_rows = conn.execute(
            f"""
            SELECT
                c.id AS chunk_id, c.doc_id, c.page_number, c.chunk_type,
                c.clause_numbers, c.content,
                d.title, d.doc_type, d.package, d.date_of_issue, d.effective_date,
                d.amends_doc_id, d.amends_clause
            FROM chunks c
            JOIN documents d ON c.doc_id = d.id
            WHERE c.doc_id = ? AND {where_sql}
            ORDER BY c.page_number, c.chunk_index
            """,
            [doc_id, *params],
        ).fetchall()
        matched = []
        for r in c_rows:
            r_clauses = json.loads(r["clause_numbers"] or "[]")
            if clause is None or clause in r_clauses or clause in r["content"]:
                matched.append(_row_to_passage(r, 0.0))
        return matched[:2] if matched else ([_row_to_passage(c_rows[0], 0.0)] if c_rows else [])

    top_score = passages[0].score if passages else 0.0
    min_amend_score = max(0.22, top_score * 0.65)

    for p in list(passages):
        # Only attach amendments for passages that are actually relevant to the query
        if p.score < min_amend_score:
            continue

        # Case A: Retrieved passage is a base doc containing a clause that has amending circular(s)
        for cl in p.clause_numbers:
            key = (p.doc_id, cl)
            if key in amend_map:
                circs = amend_map[key]
                p.amended_by = [
                    {
                        "doc_id": c["id"],
                        "title": c["title"],
                        "effective_date": c["effective_date"],
                        "amends_clause": c["amends_clause"],
                    }
                    for c in circs
                ]
                p.is_superseded = True
                # Pull in the latest circular and rank it right above the base clause it amends
                latest = circs[0]
                for c_chunk in fetch_doc_chunks(latest["id"]):
                    if c_chunk.chunk_id not in by_chunk_id:
                        c_chunk.score = p.score + 0.15
                        c_chunk.is_latest_amendment = True
                        by_chunk_id[c_chunk.chunk_id] = c_chunk
                        extras.append(c_chunk)
                    else:
                        by_chunk_id[c_chunk.chunk_id].is_latest_amendment = True
                        by_chunk_id[c_chunk.chunk_id].score = max(
                            by_chunk_id[c_chunk.chunk_id].score, p.score + 0.15
                        )

        # Case B: Retrieved passage is itself a circular -> pull in base clause and check if superseded
        if p.doc_type == "circular" and p.amends_doc_id and p.amends_clause:
            key = (p.amends_doc_id, p.amends_clause.strip())
            circs = amend_map.get(key, [])
            if circs:
                if circs[0]["id"] == p.doc_id:
                    p.is_latest_amendment = True
                else:
                    p.is_superseded = True
                    latest = circs[0]
                    for c_chunk in fetch_doc_chunks(latest["id"]):
                        if c_chunk.chunk_id not in by_chunk_id:
                            c_chunk.score = p.score + 0.20
                            c_chunk.is_latest_amendment = True
                            by_chunk_id[c_chunk.chunk_id] = c_chunk
                            extras.append(c_chunk)
                        else:
                            by_chunk_id[c_chunk.chunk_id].is_latest_amendment = True
                            by_chunk_id[c_chunk.chunk_id].score = max(
                                by_chunk_id[c_chunk.chunk_id].score, p.score + 0.20
                            )

            # Pull in the original base clause so the model can explain what changed
            amended_meta = [
                {
                    "doc_id": c["id"],
                    "title": c["title"],
                    "effective_date": c["effective_date"],
                    "amends_clause": c["amends_clause"],
                }
                for c in circs
            ]
            for b_chunk in fetch_doc_chunks(p.amends_doc_id, clause=p.amends_clause):
                if b_chunk.chunk_id not in by_chunk_id:
                    b_chunk.is_superseded = True
                    b_chunk.amended_by = amended_meta
                    b_chunk.score = max(0.05, p.score - 0.05)
                    by_chunk_id[b_chunk.chunk_id] = b_chunk
                    extras.append(b_chunk)
                else:
                    by_chunk_id[b_chunk.chunk_id].is_superseded = True
                    by_chunk_id[b_chunk.chunk_id].amended_by = amended_meta

    combined = list(by_chunk_id.values())
    combined.sort(key=lambda x: x.score, reverse=True)
    return combined[: max(top_k, 6)]

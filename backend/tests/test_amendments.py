from app.llm import _extractive_answer, extract_verified_citations
from app.retriever import retrieve_passages


def test_latest_circular_wins_over_base_clause(seeded_db, head_office_user):
    db_path, _ = seeded_db
    passages, _ = retrieve_passages(
        query="What is the DBM laying temperature and bitumen grade under clause 505.4?",
        user=head_office_user,
        db_path=db_path,
    )
    assert passages[0].doc_title == "Circular 02 - DBM Temperature Amendment"
    assert passages[0].is_latest_amendment is True
    assert any(p.doc_title == "Technical Specifications" and p.is_superseded for p in passages)

    answer = _extractive_answer("What is the DBM laying temperature?", passages)
    citations = extract_verified_citations(answer, passages)
    cited_titles = {c["doc_title"] for c in citations}

    assert "150 deg C" in answer
    assert "Circular 02 - DBM Temperature Amendment" in cited_titles
    assert "Technical Specifications" in cited_titles


def test_chained_amendments_and_as_on_date(seeded_db, head_office_user):
    db_path, _ = seeded_db
    q = "What is the retention money percentage under clause 4.12.3?"

    # Before any circular (2024-03-01): base contract 5%
    p_early, _ = retrieve_passages(q, head_office_user, as_on_date="2024-03-01", db_path=db_path)
    assert p_early[0].doc_title == "Contract Conditions"
    assert not any(p.doc_type == "circular" for p in p_early)

    # After Circular 01 (2024-08-01): 3%
    p_mid, _ = retrieve_passages(q, head_office_user, as_on_date="2024-08-01", db_path=db_path)
    assert p_mid[0].doc_title == "Circular 01 - Retention Money Amendment"
    assert p_mid[0].is_latest_amendment is True
    assert not any(p.doc_title == "Circular 06 - Retention Money 2025 Amendment" for p in p_mid)

    # Current (no date / after 2025-01-15): Circular 06 (2.5%) wins
    p_now, _ = retrieve_passages(q, head_office_user, db_path=db_path)
    assert p_now[0].doc_title == "Circular 06 - Retention Money 2025 Amendment"
    assert p_now[0].is_latest_amendment is True

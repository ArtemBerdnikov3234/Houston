"""Подключение REST API к RAG-цепочке Houston и резервному поиску."""

from functools import lru_cache
from typing import Optional

# Поля метаданных, по которым разрешена фильтрация (есть payload-индексы в Qdrant)
ALLOWED_FILTERS = ("org_code", "program", "year")


@lru_cache(maxsize=1)
def get_store():
    """Гибридное хранилище Qdrant (создаётся один раз: загрузка моделей занимает время)."""
    from src.retrieval.qdrant_store import get_vector_store

    return get_vector_store()


@lru_cache(maxsize=1)
def get_chain():
    """RAG-цепочка или None, если API-ключ LLM не настроен."""
    from src.rag.llm import MissingAPIKeyError

    try:
        from src.rag.chain import HoustonRAG

        return HoustonRAG.from_defaults()
    except MissingAPIKeyError:
        return None


def build_filter(filters: Optional[dict]):
    """{"org_code": "KSC"} -> фильтр Qdrant по metadata (как в check_qdrant.py). Пустой -> None."""
    conds = {k: v for k, v in (filters or {}).items() if k in ALLOWED_FILTERS and v not in (None, "")}
    if not conds:
        return None
    from qdrant_client import models

    return models.Filter(must=[
        models.FieldCondition(key=f"metadata.{field}", match=models.MatchValue(value=value))
        for field, value in conds.items()
    ])


def doc_to_context(doc) -> dict:
    """Document LangChain -> словарь для ответа API; строки из цепочки оборачиваются в {"text": ...}."""
    if not hasattr(doc, "page_content"):
        return {"text": str(doc)}
    m = doc.metadata or {}
    lesson_id = m.get("lesson_id")
    return {
        "text": doc.page_content,
        "lesson_id": str(lesson_id) if lesson_id is not None else None,
        "title": m.get("title"),
        "org_code": m.get("org_code"),
        "section": m.get("section"),
        "year": m.get("year"),
        "url": m.get("url"),
    }


def _unique(items: list) -> list:
    return list(dict.fromkeys(i for i in items if i))


def ask(question: str, k: int = 4, filters: Optional[dict] = None) -> dict:
    """Ответ на вопрос: {"mode", "answer", "contexts", "sources"}."""
    chain = get_chain()
    if chain is not None:
        result = chain.ask(question, filters=filters)
        return {
            "mode": "rag",
            "answer": result.answer,
            "contexts": result.context_documents[:k],
            "sources": _unique(source.url for source in result.sources),
        }

    docs = get_store().similarity_search(question, k=k, filter=build_filter(filters))
    contexts = [doc_to_context(d) for d in docs]
    return {
        "mode": "retrieval_only",
        "answer": None,
        "contexts": contexts,
        "sources": _unique(c["url"] for c in contexts),
    }

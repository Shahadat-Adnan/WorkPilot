"""
Chroma vectorstore accessor.

Provides two things:
  get_vectorstore() — lazy singleton that loads the persisted Chroma
                      collection from disk. Returns None if ingestion
                      has never been run (no data/vectorstore/ yet).
  get_embeddings()  — lazy singleton for the HuggingFace embedding model.
                      Loading sentence-transformers takes ~3 seconds the
                      first time; this ensures it only happens once per
                      process regardless of how many nodes call it.
"""

from __future__ import annotations

from src.rag.config import (
    VECTORSTORE_DIR,
    CHROMA_COLLECTION,
    EMBEDDING_MODEL,
    HF_TOKEN,
)
from src.logging_system import get_logger

logger = get_logger(__name__)

_embeddings = None
_vectorstore = None

# ── Blue-green collection swap ──────────────────────────────────────────────
#
# WHY THIS EXISTS: the old design dropped the live collection, then
# rebuilt it from scratch (see ingestion.py's git history) — any query
# that landed in that gap got an error, since its Chroma object pointed
# at a collection that had just been deleted out from under it. That
# window used to last as long as the ENTIRE embedding pass (seconds,
# scaling with corpus size).
#
# Fix: alternate between two physical collection names, "<base>_a" and
# "<base>_b". A rebuild always writes into the one NOT currently serving
# traffic, and only after that finishes does a one-line marker-file
# write flip which one is "active" — so any in-flight request is either
# fully on the old collection or fully on the new one, never on a
# collection that's mid-rebuild or deleted. The now-inactive collection
# is left alone (not immediately dropped) — it only gets cleaned up at
# the START of the *next* rebuild, giving any request that was mid-flight
# at swap time an entire reindex-interval's worth of margin to finish,
# not a race measured in milliseconds.
_ACTIVE_MARKER_PATH = VECTORSTORE_DIR / ".active_collection"


def resolve_active_collection_name() -> str:
    """
    Returns whichever physical Chroma collection name is currently live.

    Backward-compat: if this runs before any blue-green marker has ever
    been written (i.e. an existing deployment upgrading to this scheme
    for the first time), it looks for the OLD unsuffixed CHROMA_COLLECTION
    name that earlier versions of this code used directly — so upgrading
    doesn't make an already-built index look "missing" and force an
    unwanted reindex. That legacy collection is used as-is until the next
    real reindex, at which point the blue-green marker takes over for
    good (see ingestion.run_ingestion()).
    """
    try:
        suffix = _ACTIVE_MARKER_PATH.read_text().strip()
    except FileNotFoundError:
        suffix = ""

    if suffix in ("a", "b"):
        return f"{CHROMA_COLLECTION}_{suffix}"

    try:
        import chromadb

        client = chromadb.PersistentClient(path=str(VECTORSTORE_DIR))
        # list_collections() has returned either list[str] or
        # list[Collection] across different chromadb versions —
        # requirements.txt only pins ">=0.5.0", so handle both rather
        # than assuming whichever shape happens to be installed today.
        existing_names = {c if isinstance(c, str) else c.name for c in client.list_collections()}
        if CHROMA_COLLECTION in existing_names:
            return CHROMA_COLLECTION
    except Exception:
        pass

    return f"{CHROMA_COLLECTION}_a"  # fresh install, nothing exists yet


def other_collection_name(current_name: str) -> str:
    """The alternate slot a rebuild should write into — see module docstring above."""
    if current_name == f"{CHROMA_COLLECTION}_a":
        return f"{CHROMA_COLLECTION}_b"
    return f"{CHROMA_COLLECTION}_a"


def set_active_collection_name(name: str) -> None:
    """
    The one moment a rebuild goes live — flips a few bytes in one small
    file. Called by ingestion.run_ingestion() once the new collection is
    fully built, never before.
    """
    suffix = "a" if name == f"{CHROMA_COLLECTION}_a" else "b"
    _ACTIVE_MARKER_PATH.write_text(suffix)


def get_embeddings():
    global _embeddings

    if _embeddings is None:
        from langchain_community.embeddings import HuggingFaceBgeEmbeddings

        logger.info(f"Loading embedding model '{EMBEDDING_MODEL}' (first call only)…")
        model_kwargs = {"device": "cpu"}
        if HF_TOKEN:
            model_kwargs["token"] = HF_TOKEN

        _embeddings = HuggingFaceBgeEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs=model_kwargs,
            encode_kwargs={"normalize_embeddings": True},
            # bge models are trained asymmetrically — queries get this
            # instruction prefix, passages (job postings) don't. This is
            # NOT applied to embed_documents(), only embed_query(), which
            # is exactly the asymmetry the model expects. Omitting this
            # would silently lose most of bge's advantage over MiniLM.
            query_instruction="Represent this sentence for searching relevant passages: ",
        )
        logger.info("Embedding model ready.")

    return _embeddings


def get_vectorstore():
    """
    Returns the loaded Chroma vectorstore, or None if no index exists yet.
    Caller is responsible for checking the None case and surfacing a helpful
    message to the user ('Run ingestion first').
    """

    global _vectorstore

    if _vectorstore is not None:
        return _vectorstore

    if not VECTORSTORE_DIR.exists():
        logger.warning("No vectorstore found at data/vectorstore/ — run ingestion first.")
        return None

    try:
        from langchain_community.vectorstores import Chroma

        collection_name = resolve_active_collection_name()
        _vectorstore = Chroma(
            collection_name=collection_name,
            embedding_function=get_embeddings(),
            persist_directory=str(VECTORSTORE_DIR),
        )
        count = _vectorstore._collection.count()
        logger.info(f"Vectorstore loaded — collection '{collection_name}', {count} documents.")
        return _vectorstore

    except Exception:
        logger.exception("Failed to load vectorstore.")
        return None


def invalidate_vectorstore() -> None:
    """
    Called by ingestion after a fresh index build so the next call to
    get_vectorstore() loads the newly built collection instead of the
    stale in-memory reference.
    """

    global _vectorstore
    _vectorstore = None

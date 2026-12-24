import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import declarative_base

from oce.infrastructure.persistence.models import (
    BlobChunkModel,
    BlobModel,
    ChunkModel,
    SymbolOccurrenceModel,
)
from oce.infrastructure.persistence.symbol_search_store import SymbolSearchStore
from tests.conftest import make_sha256


@pytest.mark.asyncio
async def test_symbol_search_preserves_same_chunk_across_blobs_and_prioritizes_endpoints():
    Base = declarative_base()
    for model in (BlobModel, ChunkModel, BlobChunkModel, SymbolOccurrenceModel):
        model.__table__.to_metadata(Base.metadata)

    engine = create_async_engine("sqlite+aiosqlite:///:memory:", echo=False)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    shared_hash = make_sha256("def shared_handler(): pass")
    blob_a = make_sha256("blob_a")
    blob_b = make_sha256("blob_b")

    async with factory() as session:
        session.add(ChunkModel(content_hash=shared_hash, content="def shared_handler(): pass", content_size=26))
        session.add_all(
            [
                BlobModel(blob_name=blob_a, path="a.py", content_size=26, status="ready"),
                BlobModel(blob_name=blob_b, path="b.py", content_size=26, status="ready"),
            ]
        )
        session.add_all(
            [
                BlobChunkModel(blob_name=blob_a, content_hash=shared_hash, chunk_index=0, start_line=1, end_line=2),
                BlobChunkModel(blob_name=blob_b, content_hash=shared_hash, chunk_index=0, start_line=1, end_line=2),
            ]
        )
        session.add_all(
            [
                SymbolOccurrenceModel(
                    identifier="shared_handler",
                    kind="definition",
                    blob_name=blob_a,
                    content_hash=shared_hash,
                    start_line=1,
                    end_line=2,
                ),
                SymbolOccurrenceModel(
                    identifier="shared_handler",
                    kind="endpoint",
                    blob_name=blob_a,
                    content_hash=shared_hash,
                    start_line=1,
                    end_line=2,
                ),
                SymbolOccurrenceModel(
                    identifier="shared_handler",
                    kind="definition",
                    blob_name=blob_b,
                    content_hash=shared_hash,
                    start_line=1,
                    end_line=2,
                ),
            ]
        )
        await session.commit()

    store = SymbolSearchStore(factory)
    hits = await store.search_exact(identifiers=["shared_handler"], top_k=10)
    top_one = await store.search_exact(identifiers=["shared_handler"], top_k=1)

    # Also verify distinct line spans inside the same blob with identical content_hash are kept.
    async with factory() as session:
        session.add(
            BlobChunkModel(blob_name=blob_a, content_hash=shared_hash, chunk_index=1, start_line=10, end_line=12)
        )
        await session.commit()
    span_hits = await store.search_exact(identifiers=["shared_handler"], allowed_blob_names=[blob_a], top_k=10)
    await engine.dispose()

    assert {(h.blob_name, h.path) for h in hits} == {(blob_a, "a.py"), (blob_b, "b.py")}
    assert any(h.blob_name == blob_a and h.score == 1.0 for h in hits)
    assert len(top_one) == 1
    assert top_one[0].blob_name == blob_a
    assert top_one[0].score == 1.0
    assert {(h.start_line, h.end_line) for h in span_hits} == {(1, 2), (10, 12)}

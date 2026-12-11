"""Shared pytest fixtures.

Integration tests use a separate database (airline_support_test by default) so
they never touch your real data. It's created if missing and migrated with
Alembic, exactly like a real database. If Postgres isn't reachable, those
tests are skipped with a message instead of failing, unless REQUIRE_DB is set
(CI sets it, so a broken database can't turn into a quietly green build).
"""

import os
from collections.abc import Iterator

import pytest
from alembic.config import Config
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker

from alembic import command
from app.config import get_settings
from app.llm import FakeLLMClient


def _test_database_url() -> str:
    explicit = os.environ.get("TEST_DATABASE_URL")
    if explicit:
        return explicit
    url = make_url(get_settings().database_url)
    return url.set(database=f"{url.database}_test").render_as_string(hide_password=False)


@pytest.fixture(scope="session")
def db_engine() -> Iterator[Engine]:
    url = make_url(_test_database_url())

    # Create the test database if needed, via the default "postgres" database.
    admin = create_engine(url.set(database="postgres"), isolation_level="AUTOCOMMIT")
    try:
        with admin.connect() as conn:
            exists = conn.scalar(
                text("SELECT 1 FROM pg_database WHERE datname = :name"), {"name": url.database}
            )
            if not exists:
                conn.execute(text(f'CREATE DATABASE "{url.database}"'))
    except OperationalError as exc:
        message = f"Postgres not reachable (start it with `docker compose up -d`): {exc}"
        if os.environ.get("REQUIRE_DB"):
            pytest.fail(message)
        pytest.skip(message)
    finally:
        admin.dispose()

    # Build the schema the same way production does: by running the migrations.
    rendered = url.render_as_string(hide_password=False)
    alembic_cfg = Config("alembic.ini")
    alembic_cfg.set_main_option("sqlalchemy.url", rendered.replace("%", "%%"))
    command.upgrade(alembic_cfg, "head")

    engine = create_engine(url)
    yield engine
    engine.dispose()


@pytest.fixture
def db_session(db_engine: Engine) -> Iterator[Session]:
    """A session on the test database, emptied after each test."""
    session = sessionmaker(bind=db_engine, expire_on_commit=False)()
    try:
        yield session
    finally:
        session.rollback()
        session.execute(text("TRUNCATE documents, requests RESTART IDENTITY CASCADE"))
        session.commit()
        session.close()


@pytest.fixture
def fake_llm() -> FakeLLMClient:
    return FakeLLMClient(dimensions=get_settings().embedding_dimensions)

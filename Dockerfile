# API image: used by Render to run the FastAPI app.
# Build:  docker build -t airdesk-api .
# Run:    docker run --rm -p 8000:8000 --env-file .env airdesk-api

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /srv

# Install only the dependencies listed in pyproject.toml, before copying the code,
# so this slow layer is cached and reused when only the code changes.
COPY pyproject.toml ./
RUN python -c "import tomllib; print('\n'.join(tomllib.load(open('pyproject.toml', 'rb'))['project']['dependencies']))" > requirements.txt \
    && pip install -r requirements.txt \
    && rm requirements.txt

COPY app ./app
COPY alembic.ini ./
COPY alembic ./alembic

# Don't run as root inside the container.
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000

# Apply any new migrations, then start the API. Render sets $PORT.
CMD ["sh", "-c", "alembic upgrade head && exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]

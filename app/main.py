from fastapi import FastAPI

from app.routers import ask, logs

app = FastAPI(title="airdesk", version="0.1.0")
app.include_router(ask.router)
app.include_router(logs.router)


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness check: the API process is up and answering."""
    return {"status": "ok"}

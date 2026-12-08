from fastapi import FastAPI

app = FastAPI(title="airdesk", version="0.1.0")


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness check: the API process is up and answering."""
    return {"status": "ok"}

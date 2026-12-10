from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.routers import ask, logs

app = FastAPI(title="airdesk", version="0.1.0")

# Let the web UI (a different origin: another port locally, another domain when
# deployed) call the API from the browser. Only GET and POST are used.
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_origins,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

app.include_router(ask.router)
app.include_router(logs.router)


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness check: the API process is up and answering."""
    return {"status": "ok"}

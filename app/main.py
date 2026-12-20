from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.utils.logger import get_logger
from app.utils.tracing import project_name, tracing_enabled

log = get_logger(__name__)

app = FastAPI(title="Interview Prep Agent", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)

if tracing_enabled():
    log.info("LangSmith tracing is ON (project: %s)", project_name())
else:
    log.info("LangSmith tracing is OFF (set LANGSMITH_TRACING=true and LANGSMITH_API_KEY to enable)")

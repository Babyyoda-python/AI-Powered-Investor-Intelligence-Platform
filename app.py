from dotenv import load_dotenv

# Observability (principle 4) is configured before anything else is
# imported, so the HTTP clients and FastAPI are instrumented.
load_dotenv()
from observability.setup import app_version, configure_observability, instrument_app  # noqa: E402

configure_observability()

from fastapi import FastAPI, Request  # noqa: E402
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import os  # noqa: E402

from database.metrics import get_metrics
from database.postgres_sql import create_database
from database.create_table import create_tables
from vectorstore.create_index import create_index
from routes.ingestion import router as ingestion_router
from routes.chat import router as chat_router
from routes.cache import router as cache_router
from routes.feedback import router as feedback_router
from guardrails.errors import register_error_handlers
from cache.redis_client import get_redis
from cache.config import settings as cache_settings
from observability.tracing import (
    current_trace_id,
    finish_request_cost,
    set_attributes,
    start_request_cost,
)

app = FastAPI(
    title="AI-Powered Investor Intelligence Platform",
    version=app_version()
)
instrument_app(app)


@app.middleware("http")
async def trace_request(request: Request, call_next):
    """Total LLM cost on the request's span; trace ID in the response so a
    user report can be matched to its trace in Application Insights."""
    token = start_request_cost()
    try:
        response = await call_next(request)
    finally:
        cost = finish_request_cost(token)
        set_attributes(**{"invint.request.cost_usd": cost, "service.version": app_version()})
    trace_id = current_trace_id()
    if trace_id:
        response.headers["X-Trace-Id"] = trace_id
    return response

# Guardrails (layer 7): safe error responses with an error ID; details are
# logged server-side only.
register_error_handlers(app)


@app.on_event("startup")
def startup_event():
    """
    Initialize database and vector index on app startup.
    """
    create_database()
    create_tables()
    
    try:
        create_index(
            endpoint=os.getenv("AZURE_SEARCH_ENDPOINT"),
            api_key=os.getenv("AZURE_SEARCH_API_KEY"),
            index_name=os.getenv("AZURE_SEARCH_INDEX_NAME")
        )
    except Exception as e:
        print(f"Warning: Could not create vector index: {e}")

app.include_router(
    ingestion_router,
    prefix="/api",
    tags=["Ingestion"]
)

app.include_router(
    chat_router,
    prefix="/api",
    tags=["Chat"]
)

app.include_router(
    cache_router,
    prefix="/api",
    tags=["Cache"]
)

app.include_router(
    feedback_router,
    prefix="/api",
    tags=["Feedback"]
)

app.mount(
    "/static",
    StaticFiles(directory="static"),
    name="static"
)

templates = Jinja2Templates(
    directory="templates"
)


@app.get("/")
def dashboard(request: Request):
    """
    Render dashboard UI.
    """
    metrics = get_metrics()

    return templates.TemplateResponse(
        request=request,
        name="dashboard.html",
        context={
            "metrics": metrics,
            "total_companies": len(metrics),
            "total_reports": len(metrics)
        }
    )


@app.get("/api/metrics")
def metrics():
    """
    Return KPI metrics.
    """
    return JSONResponse(
        content=get_metrics()
    )


@app.get("/health")
def health():
    # Redis is optional: the app stays healthy without it, caching just
    # switches off, so its state is reported but does not fail the check.
    if not cache_settings.enabled:
        cache_status = "disabled"
    else:
        cache_status = "connected" if get_redis() is not None else "unavailable"
    return {
        "status": "healthy",
        "cache": cache_status,
        "observability": os.environ.get("INVINT_OBSERVABILITY_MODE", "off"),
        "version": app_version()
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000
    )
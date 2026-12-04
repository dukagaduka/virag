from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import Response

from virag import metrics
from virag.responses import OrjsonResponse


router = APIRouter()


@router.get("/health", summary="Liveness")
async def health():
    return {"status": "ok"}


@router.get("/ready", summary="Readiness: what the backends answer right now")
async def ready(request: Request):
    """200 while every backend a chat with RAG needs answers, 503 otherwise; either way
    the body names each backend's state (`Readiness`)."""
    report = await request.app.state.readiness.report()

    return OrjsonResponse(status_code=200 if report["status"] == "ready" else 503, content=report)


@router.get("/metrics", summary="Prometheus metrics", operation_id="metrics")
async def prometheus_metrics() -> Response:
    body, content_type = metrics.render_latest()

    return Response(content=body, media_type=content_type)

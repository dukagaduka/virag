import asyncio
import logging
import os
import resource
import sys
from contextlib import AsyncExitStack, asynccontextmanager

from fastapi import Depends, FastAPI

from virag.settings import Settings, SettingsError
from virag.errors import ApiError, install_error_handlers
from virag.responses import OrjsonResponse
from virag.clients.qdrant_store import QdrantStore
from virag.clients.reranker_client import RerankerClient
from virag.clients.retriever_client import RetrieverClient
from virag.clients.tiler_client import TilerClient
from virag.clients.valkey_store import ValkeyStore
from virag.clients.vlm_client import VLMClient
from virag.binding import Binding
from virag.coordination import Coordinator
from virag.enroll import Enroller
from virag.middleware import Admission, RequestMetrics
from virag.rag import Rag
from virag.readiness import Readiness
from virag.reconcile import Reconciler
from virag.request_id import RequestId, RequestIdLog
from virag.revision import RevisionManager
from virag.utils import cancel, every
from virag.api import enroll as enroll_api
from virag.api import chat_completions as chat_completions_api
from virag.api import models as models_api
from virag.api import ops as ops_api
from virag.api import revision as revision_api
from virag.api.auth import require_admin_key, require_api_key


log = logging.getLogger("virag")


DESCRIPTION = "OpenAI-compatible /v1 proxy that enables pixel-RAG over Qdrant + doc-tiler on demand"


def configure_logging() -> None:
    """Send structured logs to stdout at the LOG_LEVEL from the environment; every line
    names the request it was written for."""
    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)-8s %(name)s [%(request_id)s]: %(message)s",
        stream=sys.stdout,
    )

    for handler in logging.getLogger().handlers:
        handler.addFilter(RequestIdLog())


async def _require_dependency(name: str, coro) -> None:
    """Run a dependency check; a failure is fatal — the service is useless without it."""
    try:
        await coro
        log.info("dependency ok: %s", name)

    except ApiError as e:
        log.critical("dependency check failed (%s): %s | details=%s", name, e.message, e.details)
        raise


async def _check_reranker(reranker: RerankerClient | None, settings: Settings) -> None:
    """The reranker is optional: off, or failing its check, it is logged and chat goes
    on with the retriever's order until it answers."""
    rs = settings.reranker_settings

    if reranker is None:
        ignored = sorted(f"RERANKER_{name.upper()}" for name in rs.model_fields_set - {"base_url"})
        log.warning(
            "reranker: off (RERANKER_BASE_URL unset); the VLM gets all RETRIEVER_TOP_K=%d candidates%s",
            settings.retriever_settings.top_k,
            f"; ignored: {', '.join(ignored)}" if ignored else "",
        )

        return

    try:
        await reranker.check_connection()
        log.info("dependency ok: reranker (top_n=%d threshold=%s)", rs.top_n, rs.threshold)

    except ApiError as e:
        log.warning(
            "reranker check failed, chat uses the retriever's order until it answers: %s | details=%s",
            e.message, e.details,
        )


def _warn_open_routes(settings: Settings) -> None:
    """An empty key leaves its routes open to anyone who reaches the port."""
    if not settings.api_key:
        log.warning("VIRAG_API_KEY is empty: /v1/* is open")

    if not settings.admin_api_key:
        log.warning("VIRAG_ADMIN_API_KEY is empty: /enroll and /revision are open")


def _require_descriptors(settings: Settings) -> None:
    """The process may open as many files as its settings can make it need: found out
    here, not under load — where a process out of descriptors drops connections and logs
    nothing."""
    limit, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
    needed = settings.descriptors_needed

    if limit != resource.RLIM_INFINITY and limit < needed:
        message = (
            f"this process may open {limit} files but its settings need up to {needed} "
            f"(the requests served at once, the pools of connections to the backends and a reserve): "
            f"raise the limit (`ulimits: nofile` in compose) or lower VIRAG_MAX_CONCURRENT_* / *_MAX_CONNECTIONS"
        )
        log.critical("FATAL: %s", message)

        raise SettingsError(message)

    log.info("descriptors: the limit is %s, the settings need up to %d", limit, needed)


@asynccontextmanager
async def lifespan(app: FastAPI):

    configure_logging()

    settings = Settings.from_env()
    _require_descriptors(settings)

    # Every client registers its own shutdown as soon as it exists, so a failed
    # dependency check below still closes whatever was already opened (LIFO).
    async with AsyncExitStack() as stack:
        store = QdrantStore.from_settings(settings.qdrant_settings, settings.http_settings)
        stack.push_async_callback(store.close)

        valkey = ValkeyStore.from_settings(settings.valkey_settings)
        stack.push_async_callback(valkey.close)

        retriever = RetrieverClient.from_settings(settings.retriever_settings, settings.http_settings)
        stack.push_async_callback(retriever.close)

        reranker = None
        if settings.reranker_settings.enabled:
            reranker = RerankerClient.from_settings(settings.reranker_settings, settings.http_settings)
            stack.push_async_callback(reranker.close)

        tiler = TilerClient.from_settings(settings.tiler_settings, settings.http_settings)
        stack.push_async_callback(tiler.close)

        vlm = VLMClient.from_settings(settings.vlm_settings, settings.http_settings)
        stack.push_async_callback(vlm.close)

        _warn_open_routes(settings)

        # Every dependency is essential; a failed check refuses startup.
        await _require_dependency("qdrant", store.ensure_collection())
        await _require_dependency("retriever", retriever.check_connection())
        store.check_vector_size(retriever.dimension)
        await _require_dependency("tiler", tiler.check_connection())
        await _require_dependency("vlm", vlm.check_connection())
        await _require_dependency("valkey", valkey.check_connection())
        await _check_reranker(reranker, settings)

        # Refuse a collection embedded from another tiler volume; bind a fresh one; find
        # out whether the collection is this retriever's.
        binding = Binding(store, tiler, retriever, signature_threshold=settings.retriever_settings.signature_threshold)
        render_version = await binding.enforce()

        # This process's lease: everything it holds cluster-wide hangs on it. The
        # heartbeat is cancelled after the jobs below, and the lease handed back last.
        coordinator = Coordinator(valkey, store, process_ttl_sec=settings.coordination_settings.process_ttl_sec)
        await coordinator.register()
        stack.push_async_callback(coordinator.close)

        heartbeat_task = asyncio.create_task(coordinator.heartbeat())
        stack.push_async_callback(cancel, heartbeat_task)

        enroller = Enroller(store, coordinator, tiler, retriever, settings.enroll_settings)
        reconciler = Reconciler(store, coordinator, tiler, enroller, binding)

        revision = RevisionManager(store, coordinator, tiler, reconciler, binding, settings.revision_settings)

        rag = Rag(
            store,
            tiler,
            retriever,
            reranker,
            settings.rag_settings,
            settings.retriever_settings,
            settings.reranker_settings,
        )
        stack.push_async_callback(revision.close)

        async def upkeep() -> None:
            """What a process does at startup and then on the reconcile interval: bring the
            serving collection to what the tiler holds (in the process leading reconcile)."""
            with RequestId.scope("upkeep"):
                await reconciler.run()

        # Repair what an earlier crash left before serving.
        await upkeep()

        # A collection embedded from another render_version answers chat with
        # RENDER_VERSION_MISMATCH until rebuilt; with the flag on it is rebuilt right away.
        await revision.revise_if_stale(auto=settings.revision_settings.revision_on_render_mismatch)

        # Registered last, so it is cancelled first — before the clients it uses close.
        upkeep_task = asyncio.create_task(
            every(settings.reconcile_settings.interval_sec, upkeep, name="periodic upkeep")
        )
        stack.push_async_callback(cancel, upkeep_task)

        app.state.settings = settings
        app.state.store = store
        app.state.coordinator = coordinator
        app.state.binding = binding
        app.state.readiness = Readiness(store, valkey, tiler, retriever, vlm, reranker, binding)
        app.state.enroller = enroller
        app.state.rag = rag
        app.state.retriever = retriever
        app.state.reranker = reranker
        app.state.tiler = tiler
        app.state.vlm = vlm
        app.state.revision = revision

        log.info(
            "ready: qdrant=%s vector_size=%d collection=%s distance=%s valkey_prefix=%s retriever=%s reranker=%s tiler=%s vlm=%s model=%s render_version=%s",
            settings.qdrant_settings.base_url,
            settings.qdrant_settings.vector_size,
            settings.qdrant_settings.collection_name,
            settings.qdrant_settings.distance_type.value,
            settings.valkey_settings.prefix,
            settings.retriever_settings.base_url,
            settings.reranker_settings.base_url or "off",
            settings.tiler_settings.base_url,
            settings.vlm_settings.base_url,
            settings.vlm_settings.model_name,
            render_version,
        )

        yield


def create_app() -> FastAPI:
    """Build the FastAPI app with error handlers and all routers mounted."""

    app = FastAPI(
        title="Virag Pixel-RAG Proxy",
        version="0.1.0",
        description=DESCRIPTION,
        lifespan=lifespan,
        default_response_class=OrjsonResponse,
    )
    install_error_handlers(app)
    install_middleware(app)
    include_routers(app)

    return app


def install_middleware(app: FastAPI) -> None:
    """What wraps every request: its id, outermost, then its metrics, then the ceiling
    on how many of its kind are served at once."""
    app.add_middleware(Admission)
    app.add_middleware(RequestMetrics)
    app.add_middleware(RequestId)


def include_routers(app: FastAPI) -> None:
    """Mount every router with its key; /health, /ready and /metrics stay open for
    orchestrators and Prometheus."""
    admin = [Depends(require_admin_key)]
    user = [Depends(require_api_key)]

    app.include_router(ops_api.router, tags=["ops"])
    app.include_router(enroll_api.router, tags=["enroll"], dependencies=admin)
    app.include_router(revision_api.router, tags=["revision"], dependencies=admin)
    app.include_router(chat_completions_api.router, tags=["v1"], dependencies=user)
    app.include_router(models_api.router, tags=["v1"], dependencies=user)


app = create_app()

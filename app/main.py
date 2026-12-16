"""HTTP-сервис: прогноз миграционного баланса молодежи города по 12 направлениям.

    uvicorn app.main:app --port 8000
"""

from __future__ import annotations

import hashlib
import logging
from contextlib import asynccontextmanager
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.model_store import LoadedModel, ModelNotAvailable, load_release
from app.request_log import setup_logging
from app.settings import Settings
from ymig.schemas import CityScores

SERVICE_VERSION = "1.0.0"
log = logging.getLogger("service")


class WeakDirection(BaseModel):
    direction: str
    name: str
    below_average_by: float = Field(description="На сколько баллов ниже среднего по обучающей выборке")


class PredictResponse(BaseModel):
    predicted_class: str = Field(description="outflow | stable | inflow")
    predicted_label_ru: str
    probabilities: dict[str, float]
    weak_directions: list[WeakDirection]
    model_version: str
    data_version: str
    request_id: str
    processing_ms: float


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    req_log = setup_logging(settings.log_path, settings.log_level)
    state: dict[str, LoadedModel | str | None] = {"model": None, "load_error": None}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        try:
            state["model"] = load_release(settings.releases_dir, settings.model_version)
            log.info("model loaded: %s", state["model"].version)
        except ModelNotAvailable as e:
            state["load_error"] = str(e)
            log.error("model not loaded: %s", e)
        yield

    app = FastAPI(
        title="Миграционная привлекательность городов для молодежи",
        version=SERVICE_VERSION,
        description="Учебный сервис (путь В). Данные синтетические, если не подключена реальная выгрузка.",
        lifespan=lifespan,
    )

    def model_version() -> str:
        m = state["model"]
        return m.version if isinstance(m, LoadedModel) else "none"

    def write_log(request: Request, status: int, extra: dict) -> None:
        req_log.info("request", extra={"payload": {
            "request_id": request.state.request_id,
            "method": request.method,
            "path": request.url.path,
            "status": status,
            "processing_ms": round((perf_counter() - request.state.started) * 1000, 2),
            "model_version": model_version(),
            "input_bytes": getattr(request.state, "input_bytes", 0),
            "input_sha8": getattr(request.state, "input_sha8", None),
            **extra,
        }})

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        request.state.request_id = uuid4().hex[:12]
        request.state.started = perf_counter()
        if request.method == "POST":
            body = await request.body()
            request.state.input_bytes = len(body)
            request.state.input_sha8 = hashlib.sha256(body).hexdigest()[:8]
            if len(body) > settings.max_body_bytes:
                response = JSONResponse(
                    status_code=413,
                    content={"error": "payload_too_large", "limit_bytes": settings.max_body_bytes,
                             "request_id": request.state.request_id},
                )
                write_log(request, 413, {"error_type": "payload_too_large"})
                return response
        try:
            response = await call_next(request)
        except Exception:  # noqa: BLE001 — пользователю не отдаем traceback
            log.exception("unhandled error request_id=%s", request.state.request_id)
            write_log(request, 500, {"error_type": "internal_error"})
            return JSONResponse(status_code=500, content={"error": "internal_error", "request_id": request.state.request_id})
        response.headers["X-Request-ID"] = request.state.request_id
        if request.url.path == "/predict" and response.status_code != 200 and not getattr(request.state, "logged", False):
            write_log(request, response.status_code, {"error_type": getattr(request.state, "error_type", "http_error")})
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        # Не возвращаем пользователю присланные значения обратно (поле input) — только место и причину
        details = [{"loc": [str(x) for x in e["loc"]], "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
        request.state.error_type = "validation_error"
        return JSONResponse(status_code=422, content={
            "error": "validation_error", "detail": details, "request_id": request.state.request_id,
        })

    @app.get("/health")
    def health():
        if isinstance(state["model"], LoadedModel):
            return {"status": "ok", "model_loaded": True, "model_version": model_version()}
        return JSONResponse(status_code=503, content={"status": "unavailable", "model_loaded": False,
                                                      "reason": state["load_error"]})

    @app.get("/version")
    def version():
        m = state["model"]
        if not isinstance(m, LoadedModel):
            return JSONResponse(status_code=503, content={"service_version": SERVICE_VERSION, "model_version": None})
        return {
            "service_version": SERVICE_VERSION,
            "model_version": m.version,
            "model_type": m.meta.get("model_type"),
            "feature_set": m.meta.get("feature_set"),
            "data_version": m.meta.get("data_version"),
            "data_source": m.meta.get("data_source", {}).get("kind"),
            "git_commit": m.meta.get("git_commit"),
            "mlflow_run_id": m.meta.get("mlflow_run_id"),
            "registry": {k: m.release.get(k) for k in ("registered_model", "registry_version")},
            "test_macro_f1": m.metrics.get("test_macro_f1"),
        }

    @app.post("/predict", response_model=PredictResponse)
    def predict(payload: CityScores, request: Request):
        m = state["model"]
        if not isinstance(m, LoadedModel):
            request.state.error_type = "model_unavailable"
            return JSONResponse(status_code=503, content={"error": "model_unavailable",
                                                          "request_id": request.state.request_id})
        result = m.predict(payload)
        processing_ms = round((perf_counter() - request.state.started) * 1000, 2)
        write_log(request, 200, {"predicted_class": result["predicted_class"]})
        request.state.logged = True
        return PredictResponse(
            **result,
            model_version=m.version,
            data_version=m.meta.get("data_version", "unknown"),
            request_id=request.state.request_id,
            processing_ms=processing_ms,
        )

    return app


app = create_app()

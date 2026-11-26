"""FastAPI app: POST /v1/decide plus operational routes."""
from __future__ import annotations

from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from .models import DecideRequest, DecideResponse
from .profiles import DEFAULT_PROFILES_PATH, Profile, default_profile_name, load_profiles
from .providers import build_provider
from .providers.base import DecisionProvider, ProviderError, UnsupportedError
from .service import BadAudioError, decide

REPO_ENV = Path(__file__).resolve().parents[3] / ".env"


def _error(status: int, code: str, **extra) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, **extra}})


def create_app(profiles_path: Path | None = None) -> FastAPI:
    load_dotenv(REPO_ENV)
    profiles: dict[str, Profile] = load_profiles(profiles_path or DEFAULT_PROFILES_PATH)
    providers: dict[str, DecisionProvider] = {}

    def provider_for(p: Profile) -> DecisionProvider:
        if p.name not in providers:
            providers[p.name] = build_provider(p.provider, p.model, p.params)
        return providers[p.name]

    app = FastAPI(title="Decision Engine", version="0.1.0")

    @app.post("/v1/decide", response_model=DecideResponse)
    async def post_decide(req: DecideRequest):
        name = req.profile or default_profile_name()
        profile = profiles.get(name)
        if profile is None:
            return _error(404, "unknown_profile", reason=f"no profile named {name!r}")
        try:
            return await decide(req, profile, provider_for(profile))
        except UnsupportedError as e:
            return _error(422, "unsupported", reason=e.reason)
        except BadAudioError as e:
            return _error(422, "bad_audio", reason=str(e))
        except ProviderError as e:
            return _error(502, e.code, vendor=e.vendor, retryable=e.retryable)

    @app.get("/v1/providers")
    async def list_providers():
        out = []
        for p in profiles.values():
            entry = {"profile": p.name, "provider": p.provider, "model": p.model}
            try:
                entry["capabilities"] = provider_for(p).capabilities.as_dict()
            except KeyError as e:
                entry["error"] = str(e)
            out.append(entry)
        return out

    @app.get("/healthz")
    async def healthz():
        return {"ok": True}

    return app


def app() -> FastAPI:  # uvicorn --factory decision_engine.api:app
    return create_app()

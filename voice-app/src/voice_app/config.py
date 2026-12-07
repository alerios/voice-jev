"""Settings from environment, with the repo-root .env loaded if present."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

CLOUDFLARE_DEFAULT_MODEL = "@cf/deepgram/aura-1"
CLOUDFLARE_DEFAULT_VOICE = "asteria"
REPO_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class Settings:
    decision_profile: str = "gemini-default"
    decision_engine_url: str = "http://localhost:8088"
    tts_provider: str = "gemini"  # gemini | cloudflare | mock
    tts_model: str = "gemini-2.5-flash-preview-tts"
    tts_voice: str = "Kore"
    public_ws_base: str = "ws://localhost:8100"
    dialogue: str = "u2_inbound"
    dialogue_outbound: str = "outbound_amd"  # used when session:new data.direction == "outbound"
    port: int = 8100
    gemini_api_key: str = ""
    calls_dir: str = "calls/"
    media_connect_timeout_s: float = 60.0
    tts_warm: bool = False
    decide_max_inflight: int = 10
    tts_timeout_s: float = 8.0
    cloudflare_account_id: str = ""
    cloudflare_api_token: str = ""
    # Transfer webhook: on a dialogue transfer, POST to a URL template containing {id} (the value of the id header
    # from session:new sip.headers) and keep the stream open until the call ends. Off unless URL and token are set.
    transfer_webhook_url: str = ""
    transfer_webhook_id_header: str = "X-Anchor-Id"
    transfer_webhook_token: str = ""
    transfer_webhook_body: str = '{"reason":"{reason}"}'
    transfer_webhook_max_wait_s: float = 3600.0  # safety cap on waiting for the call end after an accepted POST
    transfer_webhook_unknown_max_wait_s: float = 60.0  # shorter cap when the outcome is unknown, then hang up
    # Multi-process launcher (python -m voice_app.serve): W workers share the app port via SO_REUSEPORT,
    # worker k also listens on media_port_base + k, which goes into its listen URL.
    workers: int = 0  # 0 = os.cpu_count() (resolved in from_env)
    media_port_base: int = 8200
    bind_host: str = "127.0.0.1"
    tts_warm_delay_s: float = 0.0  # warm-up start delay (the launcher staggers workers by k * 2 s)
    # Engine VAD (used when the engine offers it): how much ending silence stays in the clip (None = all, i.e. the
    # per-turn endSilenceMs; the listen block then omits trailingMs) and the interval of `speaking` events.
    vad_trailing_ms: int | None = None
    engine_vad_progress_ms: int = 64

    def __post_init__(self) -> None:
        try:
            json.loads(self.transfer_webhook_body.replace("{reason}", json.dumps("sample \"reason\"")[1:-1]))
        except ValueError as e:
            raise ValueError(f"TRANSFER_WEBHOOK_BODY is not valid JSON once {{reason}} is substituted: {e}") from None

    @classmethod
    def from_env(cls, load_dotenv_file: bool = True) -> "Settings":
        if load_dotenv_file:
            load_dotenv(REPO_ROOT / ".env")
        e = os.environ
        d = cls()
        provider = e.get("TTS_PROVIDER") or d.tts_provider
        cf = provider == "cloudflare"
        voice = e.get("TTS_VOICE") or ""
        if cf and (not voice or voice == d.tts_voice):  # "Kore" is a Gemini voice name
            voice = CLOUDFLARE_DEFAULT_VOICE
        return cls(
            workers=max(1, int((e.get("WORKERS") or "").strip() or (os.cpu_count() or 1))),
            media_port_base=int((e.get("MEDIA_PORT_BASE") or "").strip() or d.media_port_base),
            bind_host=(e.get("BIND_HOST") or "").strip() or d.bind_host,
            tts_warm_delay_s=float((e.get("TTS_WARM_DELAY_S") or "").strip() or d.tts_warm_delay_s),
            vad_trailing_ms=int(t) if (t := (e.get("VAD_TRAILING_MS") or "").strip()) else d.vad_trailing_ms,
            engine_vad_progress_ms=int((e.get("ENGINE_VAD_PROGRESS_MS") or "").strip() or d.engine_vad_progress_ms),
            decision_profile=e.get("DECISION_PROFILE") or d.decision_profile,
            decision_engine_url=e.get("DECISION_ENGINE_URL") or d.decision_engine_url,
            tts_provider=provider,
            tts_model=e.get("TTS_MODEL") or (CLOUDFLARE_DEFAULT_MODEL if cf else d.tts_model),
            tts_voice=voice or d.tts_voice,
            public_ws_base=(e.get("PUBLIC_WS_BASE") or d.public_ws_base).rstrip("/"),
            dialogue=e.get("DIALOGUE") or d.dialogue,
            dialogue_outbound=e.get("DIALOGUE_OUTBOUND") or d.dialogue_outbound,
            port=int((e.get("PORT") or "").strip() or d.port),
            gemini_api_key=e.get("GEMINI_API_KEY", ""),
            calls_dir=e.get("CALLS_DIR") or d.calls_dir,
            media_connect_timeout_s=float((e.get("MEDIA_CONNECT_TIMEOUT_S") or "").strip() or d.media_connect_timeout_s),
            tts_warm=(e.get("TTS_WARM") or "").strip().lower() in ("1", "true", "yes", "on"),
            decide_max_inflight=int((e.get("DECIDE_MAX_INFLIGHT") or "").strip() or d.decide_max_inflight),
            tts_timeout_s=float((e.get("TTS_TIMEOUT_S") or "").strip() or d.tts_timeout_s),
            cloudflare_account_id=e.get("CLOUDFLARE_ACCOUNT_ID", ""),
            cloudflare_api_token=e.get("CLOUDFLARE_API_TOKEN", ""),
            transfer_webhook_url=(e.get("TRANSFER_WEBHOOK_URL") or "").strip() or d.transfer_webhook_url,
            transfer_webhook_id_header=(e.get("TRANSFER_WEBHOOK_ID_HEADER") or "").strip() or d.transfer_webhook_id_header,
            transfer_webhook_token=(e.get("TRANSFER_WEBHOOK_TOKEN") or "").strip(),
            transfer_webhook_body=(e.get("TRANSFER_WEBHOOK_BODY") or "").strip() or d.transfer_webhook_body,
            transfer_webhook_max_wait_s=float(
                (e.get("TRANSFER_WEBHOOK_MAX_WAIT_S") or "").strip() or d.transfer_webhook_max_wait_s),
            transfer_webhook_unknown_max_wait_s=float(
                (e.get("TRANSFER_WEBHOOK_UNKNOWN_MAX_WAIT_S") or "").strip() or d.transfer_webhook_unknown_max_wait_s),
        )

    def __repr__(self) -> str:  # never leak the key
        return f"Settings(profile={self.decision_profile!r}, dialogue={self.dialogue!r}, port={self.port})"

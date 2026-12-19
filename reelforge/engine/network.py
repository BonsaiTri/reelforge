"""Operating-mode resolution and runtime egress gates (RF-19).

The advertised mode must describe the actual network behavior. Three modes
(spec RF-19), derived from the *current settings* wherever possible:

=================  ==========================================================
STRICT_OFFLINE     No external network. Loopback-only processes if needed.
                   Every model/tool/asset already provisioned locally.
APPROVED_LAN       Only user-approved local providers and necessary loopback
                   services. No silent cloud fallback. (A private-LAN service
                   still needs the network — it is NOT strict offline.)
EXTERNAL           Only owner-approved external services/assets, with separate
                   credentials and notice.
=================  ==========================================================

Runtime egress points inventoried in ``docs/implementation/rf19-design.md``
§2. The ones that download on first use (HF model weights, YOLO weights, the
HyperFrames npm package) are gated here: they may only fetch in EXTERNAL
mode. In STRICT_OFFLINE/APPROVED_LAN they fail with the exact remedy instead
of silently downloading or silently switching to a cloud provider.

Mode resolution order:

1. ``REELFORGE_NETWORK_MODE`` explicit pin (strict-offline / approved-lan /
   external, with short aliases) — wins, so operators and tests can make the
   mode deterministic.
2. Otherwise derived: any configured endpoint on a public address, cloud
   fallback enabled, or asset fetching enabled ⇒ EXTERNAL; else any endpoint
   on a private/LAN address ⇒ APPROVED_LAN; else STRICT_OFFLINE.

Hosts are classified *without DNS*: a literal loopback IP or ``localhost``
is loopback, a literal private/CGNAT IP is LAN, anything else (including
bare hostnames, which would require a DNS lookup to classify) is external.
"""

from __future__ import annotations

import enum
import ipaddress
import os
from collections.abc import Sequence
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


class NetworkMode(str, enum.Enum):
    STRICT_OFFLINE = "strict-offline"
    APPROVED_LAN = "approved-lan"
    EXTERNAL = "external"


#: Environment pin that forces the mode deterministically (RF-19).
MODE_ENV = "REELFORGE_NETWORK_MODE"

_MODE_ALIASES = {
    "strict-offline": NetworkMode.STRICT_OFFLINE,
    "strict": NetworkMode.STRICT_OFFLINE,
    "offline": NetworkMode.STRICT_OFFLINE,
    "approved-lan": NetworkMode.APPROVED_LAN,
    "lan": NetworkMode.APPROVED_LAN,
    "local": NetworkMode.APPROVED_LAN,
    "external": NetworkMode.EXTERNAL,
    "explicit": NetworkMode.EXTERNAL,
    "on": NetworkMode.EXTERNAL,
}

#: CGNAT range (100.64.0.0/10) is `is_private == False` in ipaddress but is
#: unambiguously a local/provider-network range — treat it as LAN.
_CGNAT = ipaddress.ip_network("100.64.0.0/10")

LOOPBACK = "loopback"
LAN = "lan"
EXTERNAL = "external"
UNSET = "unset"


def classify_endpoint(url: str | None) -> str:
    """Classify a configured endpoint URL without touching the network.

    Returns one of ``loopback`` / ``lan`` / ``external`` / ``unset``.
    """
    if not url or not str(url).strip():
        return UNSET
    host = (urlparse(str(url).strip()).hostname or "").lower()
    if not host:
        return UNSET
    if host == "localhost":
        return LOOPBACK
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        # A bare hostname cannot be classified as local without a DNS
        # lookup — and the lookup itself is egress. Fail open to "external".
        return EXTERNAL
    if ip.is_loopback:
        return LOOPBACK
    if ip in _CGNAT or ip.is_private:
        return LAN
    return EXTERNAL


def resolve_mode(
    endpoints: Sequence[str | None],
    *,
    allow_cloud_fallback: bool = False,
    asset_fetch: bool = False,
) -> NetworkMode:
    """Derive the mode from the configured endpoints and policies."""
    kinds = {classify_endpoint(e) for e in endpoints}
    if asset_fetch:
        # REELFORGE_ASSET_FETCH=1 is an explicit operator opt-in to remote
        # downloads — that is external by definition.
        return NetworkMode.EXTERNAL
    if allow_cloud_fallback:
        # Fallback providers are built-in cloud endpoints; allowing fallback
        # means external egress is possible, so the mode must say so.
        return NetworkMode.EXTERNAL
    if EXTERNAL in kinds:
        return NetworkMode.EXTERNAL
    if LAN in kinds:
        return NetworkMode.APPROVED_LAN
    return NetworkMode.STRICT_OFFLINE


def parse_mode_pin(value: str | None) -> NetworkMode | None:
    """Parse ``REELFORGE_NETWORK_MODE``; ``None`` when unset/blank.

    Raises ``ValueError`` for an unrecognised value — a bad pin must never be
    silently treated as "offline" or "external".
    """
    if value is None or not value.strip():
        return None
    key = value.strip().lower().replace("_", "-")
    if key not in _MODE_ALIASES:
        valid = ", ".join(sorted({"strict-offline", "approved-lan", "external"}))
        raise ValueError(f"unknown {MODE_ENV} value {value!r}; expected one of: {valid}")
    return _MODE_ALIASES[key]


def _asset_fetch_enabled() -> bool:
    return os.environ.get("REELFORGE_ASSET_FETCH", "").strip().lower() in ("1", "true", "yes", "on")


def configured_endpoints(
    settings=None, llm_url: str | None = None, tts_url: str | None = None
) -> dict[str, str | None]:
    """The endpoint set the current settings would contact — no network."""
    from .. import config as _config

    fs = settings if settings is not None else _config.FeatureSettings.from_env()
    endpoints = {
        "llm": llm_url or getattr(fs, "llm_url", None) or os.environ.get("REELFORGE_LLM_URL") or None,
        "llm_secondary": (getattr(fs, "llm_secondary_url", None)
                          or os.environ.get("REELFORGE_LLM_SECONDARY_URL") or None)
        if llm_url is None else None,
        "tts": tts_url or os.environ.get("REELFORGE_TTS_URL") or None,
    }
    # The persistent TTS config file (tts.json) is part of "current settings".
    if not endpoints["tts"]:
        try:
            from . import tts as _tts

            endpoints["tts"] = _tts.load_tts_config().base_url or None
        except Exception:  # pragma: no cover — config unreadable: treat as unset
            endpoints["tts"] = None
    return endpoints


def current_mode(
    settings=None,
    llm_url: str | None = None,
    tts_url: str | None = None,
) -> NetworkMode:
    """Resolve the effective mode from the current settings.

    Explicit arguments win over persistent settings, which win over bare
    environment variables. Used by the egress gates and ``reelforge preflight``.
    """
    pin = parse_mode_pin(os.environ.get(MODE_ENV))
    if pin is not None:
        return pin

    from .. import config as _config

    fs = settings if settings is not None else _config.FeatureSettings.from_env()
    return resolve_mode(
        list(configured_endpoints(fs, llm_url, tts_url).values()),
        allow_cloud_fallback=bool(getattr(fs, "llm_allow_cloud_fallback", False)),
        asset_fetch=_asset_fetch_enabled(),
    )


class EndpointPolicyError(ValueError):
    """The requested service is not permitted by the pinned network policy."""


def check_service_url(url: str) -> None:
    """Validate app-managed service requests before any DNS or socket I/O.

    This is not a subprocess sandbox. In explicitly restricted modes use
    literal IPs (or canonicalize localhost to loopback) and direct transport.
    """
    pin = parse_mode_pin(os.environ.get(MODE_ENV))
    if pin in (None, NetworkMode.EXTERNAL):
        return
    parts = urlparse(url)
    kind = classify_endpoint(url)
    if (parts.scheme not in {"http", "https"} or parts.username is not None
            or not (kind == LOOPBACK or (pin is NetworkMode.APPROVED_LAN and kind == LAN))):
        raise EndpointPolicyError(f"{pin.value}: service destination not permitted")
    if kind == LAN:
        def origin(value: str) -> tuple[str, str | None, int | None]:
            parsed = urlparse(value)
            default_port = {"http": 80, "https": 443}.get(parsed.scheme)
            return parsed.scheme, parsed.hostname, parsed.port if parsed.port is not None else default_port

        allowed = {origin(value) for value in configured_endpoints().values() if value}
        if origin(url) not in allowed:
            raise EndpointPolicyError("approved-lan: service origin not configured")


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def open_restricted_service(request: Request, *, timeout: float):
    check_service_url(request.full_url)
    parts = urlparse(request.full_url)
    if parts.hostname == "localhost":
        netloc = "127.0.0.1" + (f":{parts.port}" if parts.port else "")
        request = Request(parts._replace(netloc=netloc).geturl(), data=request.data,
                          headers=dict(request.header_items()), method=request.get_method())
    return build_opener(ProxyHandler({}), _NoRedirect()).open(request, timeout=timeout)


def gate_blocks(mode: NetworkMode, provisioned: bool) -> bool:
    """True when a first-use download is refused in this mode.

    Downloads (HF weights, YOLO weights, the HyperFrames npm package) are
    only permitted in EXTERNAL mode. Anything else must already be
    provisioned locally.
    """
    return mode is not NetworkMode.EXTERNAL and not provisioned


def hf_model_provisioned(model_id: str, hf_cache: str | Path | None) -> bool:
    """True when a local HF snapshot exists for ``model_id`` — no network."""
    if not hf_cache:
        return False
    hub = Path(hf_cache) / f"models--{model_id.replace('/', '--')}"
    snaps = hub / "snapshots"
    try:
        return snaps.is_dir() and any(snaps.iterdir())
    except OSError:  # pragma: no cover — unreadable cache dir
        return False


def provisioning_remediation(what: str, where: str | Path, how: str) -> str:
    """The exact remedy text used when a gate blocks a first-use download."""
    return (
        f"{what} is not provisioned at {where}. "
        f"Network mode forbids first-use downloads in strict-offline/approved-lan mode. "
        f"Provision it while online: {how}. "
        f"Run `reelforge preflight` for the full gap list."
    )

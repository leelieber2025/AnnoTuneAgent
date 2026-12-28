# Copyright 2026 Zhao Li (李钊)
# Licensed under the Apache License, Version 2.0

"""What produced a report: package, dictionary, prompt, weights, and settings."""

from __future__ import annotations

import hashlib
import json
import platform
import urllib.parse
from datetime import datetime, timezone
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from .._version import __version__
from ..decide import SCHEMA_VERSION, SYSTEM_NAME
from ..hypotheses import Hypothesis
from ..markers import _TABLE
from .models import ModelChain, _renders_with_tokenizer, _task_maxlen
from .rules import _lineage_resources

_PACKAGES = ("anndata", "scanpy", "numpy", "scipy", "pandas")


def _text_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@lru_cache(maxsize=1)
def _dictionary_digest() -> str:
    # A Windows checkout can have CRLF line ends. The rows are the same.
    return hashlib.sha256(_TABLE.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


@lru_cache(maxsize=8)
def _hash_file(path: str, _size: int, _mtime_ns: int) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(1 << 24):
            digest.update(block)
    return digest.hexdigest()


def file_identity(path: str | Path) -> dict[str, Any]:
    """Name, size, and SHA-256. The hash is kept for this session while the file is unchanged."""
    file = Path(path)
    try:
        info = file.stat()
        digest = _hash_file(str(file.resolve()), info.st_size, info.st_mtime_ns)
    except OSError as exc:
        return {"file": file.name, "error": str(exc)}
    return {"file": file.name, "bytes": info.st_size, "sha256": digest}


def _packages(names: tuple[str, ...]) -> dict[str, str]:
    found = {}
    for name in names:
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            continue
    return found


def _public_url(url: str) -> str:
    """``url`` without a user name, password, or query, because reports are shared."""
    from ..local_lora import _base_url

    parts = urllib.parse.urlsplit(_base_url(url))
    host = parts.hostname or ""
    host = f"[{host}]" if ":" in host else host
    netloc = host if parts.port is None else f"{host}:{parts.port}"
    return urllib.parse.urlunsplit((parts.scheme, netloc, parts.path, "", ""))


def _model(models: ModelChain) -> dict[str, Any]:
    name = models.name
    found: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "system_prompt_sha256": _text_digest(name.system or SYSTEM_NAME),
        "maxlen": _task_maxlen(name),
        "abstain_threshold": name.abstain_threshold,
        "abstain_policy": name.abstain_policy,
        "absent_policy": name.absent_policy,
        "evidence": name.evidence,
        "use_low_pos": bool(name.use_low_pos and name.evidence == "full"),
    }
    if models.escalate is not None:
        esc: dict[str, Any] = {"source": "ask" if models.escalate.ask is not None else "openai"}
        if models.escalate.url:
            esc["url"] = _public_url(models.escalate.url)
        if models.escalate.model:
            esc["model"] = models.escalate.model
        found["escalate"] = esc
    if name.ask is not None:
        return {"source": "ask", **found}
    from ..local_lora import _base_url, _get_json, service_url

    url = name.url or name.server or service_url()
    found["server"] = _public_url(url)
    if _renders_with_tokenizer(models):
        props = _get_json(_base_url(url), "/props")
        if isinstance(props, dict):
            if props.get("build_info"):
                found["server_build"] = str(props["build_info"])
            if name.url and props.get("model_path"):
                # Remote weights cannot be hashed here. The name is what the server says.
                found["model_path"] = str(props["model_path"])
        if not name.url:
            found["weights"] = file_identity(name.base)
            if name.adapter:
                found["adapter"] = file_identity(name.adapter)
        found["packages"] = _packages(("transformers", "tokenizers", "jinja2"))
    return {"source": "url" if name.url else "local", **found}


def run_provenance(
    *,
    species: str | None,
    tissue: str | list[str] | None,
    hypotheses: list[Hypothesis],
    settings: dict[str, Any],
    models: ModelChain | None,
) -> dict[str, Any]:
    """Enough to tell two reports apart, and to repeat one of them."""
    dag = _lineage_resources(species)[0]
    scored = [
        [item.name, item.positive, item.negative, item.support, item.requires_any]
        for item in sorted(hypotheses, key=lambda item: item.name)
    ]
    return {
        "annotuneagent": __version__,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "packages": _packages(_PACKAGES),
        "species": species,
        "tissue": tissue,
        "dictionary_sha256": _dictionary_digest(),
        # Differs from another run when the caller added or changed a type.
        "hypotheses": {"count": len(scored), "sha256": _text_digest(json.dumps(scored))},
        "ontology": None if dag is None else dag.source.get("release"),
        "settings": settings,
        "model": None if models is None else _model(models),
    }

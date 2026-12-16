"""Strip secrets from text before anything leaves the machine."""

from __future__ import annotations

import re

_PATTERNS: list[tuple[re.Pattern, str]] = [
    # credentials inside URLs: https://user:pass@host
    (re.compile(r"(?i)\b([a-z][a-z0-9+.-]*://)[^\s/@]+@"), r"\1<redacted>@"),
    # well-known token shapes
    (re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{20,}\b"), "<redacted>"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"), "<redacted>"),
    (re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b"), "<redacted>"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "<redacted>"),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b"), "<redacted>"),
    (re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{5,}\b"), "<redacted>"),
    # Authorization headers
    (re.compile(r"(?i)(authorization:\s*(?:bearer|basic|token)\s+)\S+"), r"\1<redacted>"),
    (re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._~+/=-]{8,}"), r"\1<redacted>"),
    # NAME=value where NAME looks sensitive (env vars, CLI flags)
    (
        re.compile(r"(?i)\b([A-Z0-9_]*(?:KEY|TOKEN|SECRET|PASSWORD|PASSWD|PWD|CREDENTIALS?|AUTH)[A-Z0-9_]*\s*[=:]\s*)(\"[^\"]*\"|'[^']*'|\S+)"),
        r"\1<redacted>",
    ),
    (re.compile(r"(?i)(--?(?:password|passwd|token|secret|api[-_]?key|auth)(?:=|\s+))(\"[^\"]*\"|'[^']*'|\S+)"), r"\1<redacted>"),
    (re.compile(r"(?i)(\s-p)(\S{3,})"), r"\1<redacted>"),  # mysql -pSECRET
    # long opaque blobs (hex or base64) are probably keys or hashes
    (re.compile(r"\b[A-Fa-f0-9]{40,}\b"), "<hex>"),
    (re.compile(r"\b[A-Za-z0-9+/]{40,}={0,2}"), "<blob>"),
]


def redact(text: str) -> str:
    for pattern, repl in _PATTERNS:
        text = pattern.sub(repl, text)
    return text

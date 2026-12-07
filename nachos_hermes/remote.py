"""Opt-in v2 transport. No content cache, embeddings, implicit retry or local fallback."""

from __future__ import annotations

import http.client
import json
import re
import socket
import ssl
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlencode, urlsplit

MAX_RESPONSE = 32 * 1024 * 1024
MAX_REQUEST = 262144
UNSUPPORTED = frozenset(
    {
        "history",
        "revert",
        "reconciliation",
        "provenance",
        "batch",
        "atomic-batch",
        "idempotency-key",
    }
)


class RemoteError(Exception):
    """Sanitized transport/contract error; mutation outcomes may be unknown."""

    def __init__(self, code: str, *, uncertain: bool = False) -> None:
        super().__init__(code)
        self.code = code
        self.uncertain = uncertain


def profile_token(home: Path, reference: str) -> str:
    """Resolve ONLY a named value in this home's .env, never process/global env."""
    if not re.fullmatch(r"[A-Z][A-Z0-9_]{0,127}", reference):
        raise RemoteError("invalid_secret_reference")
    path = home / ".env"
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 65536:
        raise RemoteError("profile_secret_unavailable")
    matches = []
    for line in path.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip() == reference:
            matches.append(value.strip())
    if len(matches) != 1 or not re.fullmatch(r"[A-Za-z0-9._~-]{16,4096}", matches[0]):
        raise RemoteError("profile_secret_unavailable")
    return matches[0]


class RemoteClient:
    def __init__(self, home: Path, config: dict[str, Any]) -> None:
        parsed = urlsplit(config.get("remote_url", ""))
        if (
            parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
            or parsed.path not in ("", "/")
            or not parsed.hostname
        ):
            raise RemoteError("invalid_remote_url")
        if parsed.scheme != "https" and not (
            parsed.scheme == "http"
            and config.get("remote_fixture_http") is True
            and parsed.hostname in ("127.0.0.1", "::1", "localhost")
        ):
            raise RemoteError("https_required")
        self._url = parsed
        self._token = profile_token(home, config.get("remote_secret_ref", ""))
        self.timeout = config.get("remote_timeout_s", 10)
        if (
            isinstance(self.timeout, bool)
            or not isinstance(self.timeout, (int, float))
            or not 0.1 <= self.timeout <= 30
        ):
            raise RemoteError("invalid_timeout")
        self.capabilities()

    def request(self, method: str, path: str, payload: Any = None) -> dict[str, Any]:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        if data is not None and len(data) > MAX_REQUEST:
            raise RemoteError("request_too_large")
        conn = (
            http.client.HTTPSConnection(
                self._url.hostname,
                self._url.port,
                timeout=self.timeout,
                context=ssl.create_default_context(),
            )
            if self._url.scheme == "https"
            else http.client.HTTPConnection(
                self._url.hostname, self._url.port, timeout=self.timeout
            )
        )
        mutation = method != "GET"
        started = time.monotonic()
        timer = None
        try:
            conn.connect()
            transport_socket = conn.sock

            def abort() -> None:
                try:
                    if transport_socket is not None:
                        transport_socket.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

            timer = threading.Timer(max(0.001, self.timeout - (time.monotonic() - started)), abort)
            timer.daemon = True
            timer.start()
            conn.request(
                method,
                path,
                body=data,
                headers={
                    "Authorization": "Bearer " + self._token,
                    "Content-Type": "application/json",
                },
            )
            response = conn.getresponse()
            # http.client never follows redirects, including same-origin redirects.
            if 300 <= response.status < 400:
                raise RemoteError("redirect_rejected", uncertain=mutation)
            if response.status != 200:
                raise RemoteError(
                    "http_" + str(response.status), uncertain=mutation and response.status >= 500
                )
            raw = response.read(MAX_RESPONSE + 1)
            if len(raw) > MAX_RESPONSE:
                raise RemoteError("response_too_large", uncertain=mutation)
            value = json.loads(raw)
            if not isinstance(value, dict):
                raise ValueError("object required")
            return value
        except RemoteError:
            raise
        except (OSError, http.client.HTTPException, ValueError) as error:
            raise RemoteError("transport_or_invalid_response", uncertain=mutation) from error
        finally:
            if timer is not None:
                timer.cancel()
            conn.close()

    def capabilities(self) -> dict[str, Any]:
        value = self.request("GET", "/v2/capabilities")
        model = value.get("model", {})
        if (
            not isinstance(model, dict)
            or not isinstance(value.get("search"), dict)
            or not isinstance(value.get("features"), dict)
        ):
            raise RemoteError("capability_mismatch")
        if (
            value.get("apiVersion") != 2
            or value.get("entryIdentity") != "uuid"
            or value.get("aliases") != "owner-scoped"
            or value.get("defaultVisibility") != "private"
            or not isinstance(model.get("id"), str)
            or not model["id"]
            or type(model.get("dimensions")) is not int
            or model["dimensions"] < 1
            or value.get("search")
            != {
                "ordering": "0.6*cosine+0.4*ts_rank",
                "rank": "cosine_similarity",
                "threshold": False,
            }
            or any(
                value.get("features", {}).get(key) is not True
                for key in ("manifest", "resources", "stats", "promotion")
            )
        ):
            raise RemoteError("capability_mismatch")
        return value

    def call(self, operation: str, args: dict[str, Any]) -> dict[str, Any]:
        if operation in UNSUPPORTED or any(
            k in args
            for k in ("atomic", "idempotency_key", "metadata", "supersedes", "source", "scope")
        ):
            raise RemoteError("unsupported")
        # Re-negotiate rather than silently use a stale server version/model contract.
        self.capabilities()
        if operation in ("capabilities", "list", "manifest", "resources", "stats"):
            return self._collection(operation, args)
        if operation in ("get", "resource", "remove", "promote"):
            return self._entry(operation, args)
        if operation == "alias":
            self._fields(args, {"key"})
            return self.request("GET", "/v2/aliases/" + quote(args["key"], safe=""))
        if operation == "search":
            self._fields(args, {"q", "limit"})
            return self.request("GET", "/v2/search?" + urlencode(args))
        if operation == "multi_put":
            return self.multi_put(args)
        if operation == "put":
            self._fields(args, {"key", "title", "summary", "category", "body", "visibility"})
            return self.request("POST", "/v2/entries", args)
        raise RemoteError("unsupported")

    def _collection(self, operation: str, args: dict[str, Any]) -> dict[str, Any]:
        if operation in ("stats", "capabilities"):
            self._fields(args, set())
            return self.request("GET", "/v2/stats") if operation == "stats" else self.capabilities()
        self._fields(args, {"limit", "after"})
        limit = args.get("limit", 25)
        if type(limit) is not int or not 1 <= limit <= 100:
            raise RemoteError("invalid_limit")
        endpoint = "entries" if operation == "list" else operation
        return self.request("GET", "/v2/" + endpoint + "?" + urlencode(args))

    def _entry(self, operation: str, args: dict[str, Any]) -> dict[str, Any]:
        self._fields(args, {"id", "visibility"} if operation == "promote" else {"id"})
        identity = args.get("id", "")
        if not isinstance(identity, str) or not re.fullmatch(
            r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", identity
        ):
            raise RemoteError("invalid_id")
        path = "/v2/" + ("resources/" if operation == "resource" else "entries/") + identity
        if operation == "promote":
            self.request("POST", path + "/promote", {"visibility": args.get("visibility")})
            try:
                return self.request("GET", path)
            except RemoteError as error:
                raise RemoteError(error.code, uncertain=True) from error
        return self.request("DELETE" if operation == "remove" else "GET", path)

    def multi_put(self, args: dict[str, Any]) -> dict[str, Any]:
        """Bounded sequential owner-alias upserts, explicit checkpoint; not a transaction."""
        self._fields(args, {"items", "start"})
        items, start = args.get("items"), args.get("start", 0)
        if (
            not isinstance(items, list)
            or not 1 <= len(items) <= 25
            or type(start) is not int
            or not 0 <= start < len(items)
        ):
            raise RemoteError("invalid_multi_put")
        for item in items:
            if not isinstance(item, dict):
                raise RemoteError("invalid_multi_put")
            self._fields(item, {"key", "title", "summary", "category", "body"})
            if set(item) != {"key", "title", "summary", "category", "body"} or not all(
                isinstance(v, str) for v in item.values()
            ):
                raise RemoteError("invalid_multi_put")
        outcomes = []
        for index in range(start, len(items)):
            item = items[index]
            committed = False
            try:
                try:
                    entry = self.call("alias", {"key": item["key"]})["entry"]
                except RemoteError as error:
                    if error.code != "http_404":
                        raise
                    entry = {}
                if not all(entry.get(key) == value for key, value in item.items()):
                    self.call("put", item)
                    committed = True
                    entry = self.call("alias", {"key": item["key"]})["entry"]
                if not all(entry.get(key) == value for key, value in item.items()):
                    raise RemoteError("readback_conflict", uncertain=True)
                outcomes.append({"index": index, "outcome": "canonical_match", "id": entry["id"]})
            except RemoteError as error:
                # Never retry a write here. Resumption reconciles alias before any upsert.
                outcomes.append(
                    {
                        "index": index,
                        "outcome": "unknown" if error.uncertain or committed else "rejected",
                        "error": error.code,
                    }
                )
                return {"atomic": False, "outcomes": outcomes, "next": index, "complete": False}
        return {"atomic": False, "outcomes": outcomes, "next": len(items), "complete": True}

    @staticmethod
    def _fields(args: dict[str, Any], allowed: set[str]) -> None:
        if set(args) - allowed:
            raise RemoteError("unsupported_fields")


REMOTE_CONFIG_SCHEMA: list[dict[str, Any]] = [
    {
        "key": "mode",
        "description": "Storage backend (remote requires explicit enrollment).",
        "default": "local",
        "choices": ["local", "remote"],
    },
    {
        "key": "remote_url",
        "description": "Remote v2 HTTPS origin, no path/userinfo/query.",
        "default": "",
    },
    {
        "key": "remote_secret_ref",
        "description": "Name of token in THIS profile's .env; never token material.",
        "default": "",
    },
    {
        "key": "remote_timeout_s",
        "description": "Bounded remote request deadline in seconds.",
        "type": "number",
        "minimum": 0.1,
        "maximum": 30,
        "default": 10,
    },
]


def save_remote_config(home: Path, values: dict[str, Any]) -> None:
    """Hermes setup hook writes references only; fixture HTTP is manual-test-only."""
    allowed = {field["key"] for field in REMOTE_CONFIG_SCHEMA}
    selected = {key: value for key, value in values.items() if key in allowed}
    path = home / "nachos" / "config.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(selected, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


REMOTE_SCHEMA = {
    "name": "nachos_remote",
    "description": "Remote v2 memory. UUID shared references; own alias for puts. Private default. No atomic batch/history/revert/provenance. Server ordering, cosine rank is not confidence. No retries; unknown writes require canonical readback.",
    "parameters": {
        "type": "object",
        "properties": {
            "operation": {
                "type": "string",
                "enum": [
                    "get",
                    "alias",
                    "put",
                    "search",
                    "remove",
                    "promote",
                    "list",
                    "manifest",
                    "resources",
                    "resource",
                    "stats",
                    "capabilities",
                    "multi_put",
                ],
            },
            "arguments": {
                "type": "object",
                "description": "get/resource/remove: id UUID; alias: key; put: key,title,summary,category,body (private); promote: id,visibility private/team/common; search: q,limit<=100; list/manifest/resources: limit<=100,after UUID; capabilities/stats: empty; multi_put: items of five put fields,max25,start checkpoint. Partial outcomes are not atomic success.",
            },
        },
        "required": ["operation", "arguments"],
        "additionalProperties": False,
    },
}


def tool_call(client: RemoteClient, primary: bool, name: str, args: dict[str, Any]) -> str:
    try:
        if (
            name != "nachos_remote"
            or set(args) != {"operation", "arguments"}
            or not isinstance(args["arguments"], dict)
        ):
            raise RemoteError("unsupported")
        operation, values = args["operation"], args["arguments"]
        if operation in ("put", "remove", "promote", "multi_put") and not primary:
            raise RemoteError("primary_only")
        value = (
            client.capabilities()
            if operation == "capabilities" and not values
            else client.call(operation, values)
        )
        return json.dumps(value)
    except RemoteError as error:
        return json.dumps(
            {"error": error.code, "outcome": "unknown" if error.uncertain else "rejected"}
        )
    except (KeyError, TypeError, ValueError):
        return json.dumps({"error": "invalid_arguments", "outcome": "rejected"})

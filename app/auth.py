import os
from pathlib import Path

from fastapi import Header, HTTPException


def _load_api_keys() -> set[str]:
    keys = os.getenv("API_KEYS")
    if keys:
        return {k.strip() for k in keys.split(",") if k.strip()}
    env_path = Path(".env")
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            if line.startswith("API_KEYS="):
                return {k.strip() for k in line.split("=", 1)[1].split(",") if k.strip()}
    return set()


VALID_API_KEYS: set[str] = _load_api_keys()


async def require_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")):
    if not x_api_key or x_api_key not in VALID_API_KEYS:
        raise HTTPException(status_code=401, detail="invalid_api_key")
    return x_api_key

import os
import secrets

from fastapi import HTTPException, Security
from fastapi.security import APIKeyHeader

api_key_header = APIKeyHeader(
    name="X-API-Key",
    auto_error=False
)

def verify_api_key(
    api_key: str = Security(api_key_header)
):
    expected_key = os.getenv("CARDIO_API_KEY")

    if not expected_key:
        raise HTTPException(
            status_code=503,
            detail="API key not configured."
        )

    if not api_key or not secrets.compare_digest(
        api_key.encode("utf-8"),
        expected_key.encode("utf-8")
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key."
        )

    return True

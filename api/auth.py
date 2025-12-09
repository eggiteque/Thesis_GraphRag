"""
Authentifizierungsmodul für das GraphRAG-System.

Dieses Modul stellt JWT-basierte Authentifizierung mit FastAPI bereit.
Es unterstützt Login-Endpunkte, Token-Generierung und -Validierung.
"""
import os
import json
from datetime import datetime, timedelta, timezone
from typing import Optional, Dict

from fastapi import APIRouter, HTTPException, Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import jwt

SECRET_KEY = "HALLOICHBINGEHEIM"
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 120

AUTH_USERS: Optional[Dict[str, str]] = None
if os.getenv("AUTH_USERS"):
    try:
        AUTH_USERS = json.loads(os.getenv("AUTH_USERS"))
    except Exception:
        AUTH_USERS = None

SINGLE_EMAIL = "user@cgi.verification.com"
SINGLE_PASSWORD = "supersecret123!"

auth_router = APIRouter(prefix="/auth", tags=["auth"])
bearer_scheme = HTTPBearer(auto_error=False)


class LoginRequest(BaseModel):
    """Anfragemodell für Login-Anfragen."""
    email: str
    password: str


class TokenResponse(BaseModel):
    """Antwortmodell für Token-Antworten."""
    token: str
    token_type: str = "bearer"
    user: dict


def _verify_credentials(email: str, password: str) -> bool:
    """
    Überprüft Benutzeranmeldedaten gegen Umgebungsvariablen.

    Args:
        email: Die E-Mail-Adresse des Benutzers.
        password: Das Passwort des Benutzers.

    Returns:
        bool: True wenn die Anmeldedaten gültig sind, sonst False.
    """
    if AUTH_USERS is not None:
        expected = AUTH_USERS.get(email)
        return expected is not None and expected == password
    if SINGLE_EMAIL and SINGLE_PASSWORD:
        return email == SINGLE_EMAIL and password == SINGLE_PASSWORD
    return False


def _create_access_token(sub: str) -> str:
    """
    Erstellt ein JWT-Zugriffstoken für einen Benutzer.

    Args:
        sub: Der Subject (E-Mail-Adresse) des Benutzers.

    Returns:
        str: Das kodierte JWT-Token.
    """
    now = datetime.now(timezone.utc)
    payload = {
        "sub": sub,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)).timestamp()),
        "scope": "access",
    }
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)


def _extract_token(request: Request, credentials: Optional[HTTPAuthorizationCredentials]) -> str:
    """
    Extrahiert das Token aus der Anfrage (Header, Query-Parameter oder Cookie).

    Args:
        request: Die FastAPI-Anfrage.
        credentials: Optionale HTTP-Autorisierungs-Credentials.

    Returns:
        str: Das extrahierte Token.

    Raises:
        HTTPException: Wenn kein Token gefunden werden kann.
    """
    if credentials and credentials.scheme.lower() == "bearer" and credentials.credentials:
        return credentials.credentials

    qp = request.query_params.get("token") or request.query_params.get("access_token")
    if qp:
        return qp

    cookie = request.cookies.get("auth_token")
    if cookie:
        return cookie.split(" ", 1)[1] if cookie.startswith("Bearer ") else cookie

    raise HTTPException(status_code=401, detail="Missing credentials")


def get_current_user(
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
) -> dict:
    """
    Dependency-Funktion zur Authentifizierung geschützter Routen.

    Args:
        request: Die FastAPI-Anfrage.
        credentials: Optionale HTTP-Autorisierungs-Credentials.

    Returns:
        dict: Ein Dictionary mit Benutzerinformationen (E-Mail).

    Raises:
        HTTPException: Wenn das Token ungültig oder abgelaufen ist.
    """
    token = _extract_token(request, credentials)
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        sub = payload.get("sub")
        if not sub:
            raise HTTPException(status_code=401, detail="Invalid token (no subject).")
        return {"email": sub}
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Token expired.")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid token.")


@auth_router.post("/login", response_model=TokenResponse)
def login(body: LoginRequest, request: Request):
    """
    Login-Endpunkt für Benutzerauthentifizierung.

    Args:
        body: Die Login-Anfrage mit E-Mail und Passwort.
        request: Die FastAPI-Anfrage.

    Returns:
        JSONResponse: Eine Antwort mit Token und Benutzerinformationen.

    Raises:
        HTTPException: Wenn die Anmeldedaten ungültig sind.
    """
    if not _verify_credentials(body.email, body.password):
        raise HTTPException(status_code=401, detail="Invalid email or password")

    token = _create_access_token(body.email)
    user = {"email": body.email}

    resp = JSONResponse(content=TokenResponse(token=token, user=user).dict())
    resp.set_cookie(
        "auth_token",
        value=token,
        httponly=True,
        secure=False,
        samesite="lax",
        max_age=60 * ACCESS_TOKEN_EXPIRE_MINUTES,
        path="/"
    )
    return resp


@auth_router.get("/me")
def me(current=Depends(get_current_user)):
    """
    Endpunkt zur Abfrage der aktuellen Benutzerinformationen.

    Args:
        current: Der aktuelle authentifizierte Benutzer (via Dependency).

    Returns:
        dict: Ein Dictionary mit Benutzerinformationen.
    """
    return {"user": current}

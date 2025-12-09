"""
Konfiguration für das GraphRAG-System.

Dieses Modul definiert die grundlegenden Konfigurationswerte
für Port, Authentifizierung und Token-Verwaltung.
"""
import os

PORT = 5000

os.environ["AUTH_EMAIL"] = "user@cgi.verification.com"
os.environ["AUTH_PASSWORD"] = "supersecret123!"

os.environ["AUTH_SECRET_KEY"] = "HALLOICHBINGEHEIM"
os.environ["AUTH_TOKEN_TTL_MIN"] = "120"
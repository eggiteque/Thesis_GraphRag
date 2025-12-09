"""
Logging-Konfiguration für das GraphRAG-System.

Dieses Modul stellt eine Funktion zum Erstellen und Konfigurieren
von Logger-Instanzen bereit.
"""
import logging

def get_logger(name: str = "qa-backend") -> logging.Logger:
    """
    Erstellt und gibt einen konfigurierten Logger mit einem spezifischen Namen zurück.

    Diese Funktion erhält eine Logger-Instanz über das Python-Standard-Logging-Modul.
    Falls der Logger noch keine Handler hat, fügt sie einen StreamHandler mit einem
    vordefinierten Format hinzu und setzt das Logging-Level auf INFO.

    Args:
        name: Der Name des Loggers. Standardwert: "qa-backend".

    Returns:
        logging.Logger: Die konfigurierte Logger-Instanz.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s")
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger

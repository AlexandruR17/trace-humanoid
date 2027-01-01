"""Comenzile date robotului prin voce sau din butoane: din textul recunoscut, ce vrea operatorul."""
from __future__ import annotations

import re
import unicodedata

# (intenția, expresia căutată în textul fără diacritice); prima potrivire câștigă
RULES = (
    ("continua", r"\b(nu te opri|continua|continui|mergi|porneste|reia|du-te|inainte)"),
    ("stop", r"\b(stop|opreste|opreste-te|stai|asteapta|pauza)\b"),
    ("camera_salvator", r"\b(camera|arata|vezi|urmareste).*(salvator|pompier)"),
    ("camera_drona", r"\b(camera|arata|vezi|urmareste).*drona"),
    ("camera_sus", r"\b(camera|arata|vezi).*(de sus)\b"),
    ("camera_robot", r"\b(camera|arata|vezi|urmareste).*(robot|spate)"),
    ("lanterna", r"\blanterna\b"),
    ("lumina", r"\blumin"),
    ("victime", r"\b(victim|raport|ce ai gasit|cati oameni|cate persoane|supravietuitor)"),
    ("pericole", r"\b(peric|gaz|radiati|monoxid|aer|sigur)"),
    ("unde", r"\b(unde|pozitia|locatia)\b"),
)
BUTTONS = {name for name, _ in RULES} | {"replica", "impinge"}


def plain(text: str) -> str:
    """Litere mici, fără diacritice."""
    return "".join(c for c in unicodedata.normalize("NFD", text.lower()) if not unicodedata.combining(c))


def parse(text: str) -> str | None:
    s = plain(text)
    return next((name for name, rule in RULES if re.search(rule, s)), None)

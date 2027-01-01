"""Serverul interfeței web: pagini, istoric trimis pe bucăți, poze, raport și cererile din afară refuzate."""
import importlib.util
import json
import urllib.error
import urllib.request
from pathlib import Path

import pytest

PATH = Path(__file__).parents[1] / "isaac" / "trace_isaac" / "tasks" / "mission" / "web.py"


@pytest.fixture
def web():
    spec = importlib.util.spec_from_file_location("trace_web", PATH)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    w = m.WebMap(8870)
    yield w
    w.close()


def get(web, path, **headers):
    with urllib.request.urlopen(urllib.request.Request(web.url + path, headers=headers)) as r:
        return r.read(), r.headers["Content-Type"]


def code(web, path, **headers):
    with pytest.raises(urllib.error.HTTPError) as e:
        get(web, path, **headers)
    return e.value.code


def test_pages_and_scripts(web):
    html = get(web, "")[0].decode()
    for name, kind in (("app.css", "css"), ("app.js", "javascript"), ("harta.js", "javascript"), ("grafice.js", "javascript"),
                       ("sigla.svg", "svg"), ("emblema.svg", "svg")):
        assert name in html and kind in get(web, name)[1]
    assert "http://" not in html and "https://" not in html  # merge fără internet
    assert code(web, "web.py") == code(web, "..%2f..%2fweb.py") == code(web, "foto/0") == code(web, "raport") == 404
    assert code(web, "", Host="exemplu.ro") == 403


def test_history_comes_in_pieces(web):
    for i in range(5):
        web.track(("t", "gaz"), [i, None])
    a = json.loads(get(web, "stare?p=0&l=0&h=3")[0])
    assert a["istoric_de_la"] == 3 and a["istoric"] == [[3, None], [4, None]] and a["coloane"] == ["t", "gaz"]
    assert json.loads(get(web, "stare?p=0&l=0&h=99")[0])["istoric_de_la"] == 0  # pagina ține de o misiune veche


def test_photos_and_report_only_from_the_mission(web, tmp_path):
    (tmp_path / "a.png").write_bytes(b"poza")
    web.photos = [{"text": "Curte", "t": 1.0, "fisier": str(tmp_path / "a.png")}, {"text": "încă nescrisă", "t": 2.0, "fisier": str(tmp_path / "b.png")}]
    assert get(web, "foto/0") == (b"poza", "image/png") and code(web, "foto/1") == code(web, "foto/2") == 404
    assert "fisier" not in json.loads(get(web, "stare")[0])["foto"][0]  # calea de pe disc nu ajunge în pagină

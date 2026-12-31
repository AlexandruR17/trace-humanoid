"""Raportul pentru salvatori: o pagină HTML de sine stătătoare (fără internet), cu planul, secțiunea și măsurile."""
from __future__ import annotations

import html

COLORS = {"mediu": "#e0a100", "ridicat": "#d9581c", "foarte ridicat": "#b3161b"}
TRIAGE = {"roșu": "#b3161b", "galben": "#e0a100"}

CSS = """
:root{color-scheme:light}*{box-sizing:border-box}
body{margin:0;background:#eef0f2;color:#1b2430;font:16px/1.5 system-ui,"Segoe UI",Arial,sans-serif}
main{max-width:1040px;margin:0 auto;padding:28px 22px 60px}
header{background:#16263d;color:#fff;padding:22px}header div{max-width:1040px;margin:0 auto;padding:0 0 0 0}
h1{margin:0;font-size:26px}h2{font-size:19px;margin:30px 0 10px}p{margin:6px 0}
.muted{color:#5a6675}.first{background:#fff;border:2px solid #b3161b;border-radius:8px;padding:14px 18px;margin-top:20px}
.first ol{margin:6px 0 0;padding-left:22px}.first li{margin:4px 0}
.scroll{overflow-x:auto;background:#fff;border-radius:8px;padding:10px}
table{border-collapse:collapse;width:100%;background:#fff;border-radius:8px;overflow:hidden}
th,td{text-align:left;padding:9px 11px;border-bottom:1px solid #e3e7eb;vertical-align:top}th{background:#e3e8ee;font-size:14px}
.zone{white-space:nowrap}.tag{display:inline-block;color:#fff;border-radius:4px;padding:1px 8px;font-weight:600;white-space:nowrap}
svg{display:block;width:100%;min-width:680px;height:auto}ul{margin:0;padding-left:18px}
@media print{body{background:#fff}header{-webkit-print-color-adjust:exact;print-color-adjust:exact}}
"""


def _e(x) -> str:
    return html.escape(str(x))


def _n(x, unit="", nd=1) -> str:
    return "–" if x is None else f"{x:.{nd}f}".replace(".", ",").replace("-", "−") + unit


def _tag(text, color) -> str:
    return f'<span class="tag" style="background:{color}">{_e(text)}</span>'


def victims_in_order(found: list[dict]) -> list[dict]:
    """Întâi roșu, apoi galben; la aceeași prioritate, cine respiră mai prost."""
    v = [r for r in found if r["tip"].startswith("victima")]
    return sorted(v, key=lambda r: (r.get("prioritate") != "roșu", -abs((r.get("respiratie") or 0) - 16)))


def _section(zones, path, victims) -> str:
    """Secțiune pe lungul drumului: înălțimea liberă, colorată după risc."""
    x0, x1 = min(p[0] for p in path) - 0.5, max([p[0] for p in path] + [v["x"] for v in victims]) + 1.2
    sx = 960 / (x1 - x0)
    sy, base = 46.0, 178.0
    X = lambda x: 20 + (x - x0) * sx  # noqa: E731
    out = [f'<svg viewBox="0 0 1000 226" role="img" aria-label="Secțiune pe lungul drumului"><rect x="0" y="{base}" width="1000" '
           'height="8" fill="#7b8794"/>']
    for z in zones:
        a, b = X(z["x0"]), X(z["x1"])
        c = COLORS[z["risc"]]
        w = max(b - a, 6.0)
        h = 2.9 if z["inaltime"] is None else min(z["inaltime"], 2.9)
        top = base - h * sy
        out.append(f'<rect x="{a:.0f}" y="{top:.0f}" width="{w:.0f}" height="{h * sy:.0f}" fill="{c}" opacity=".22"/>')
        if z["inaltime"] is not None:
            out.append(f'<rect x="{a:.0f}" y="{top - 14:.0f}" width="{w:.0f}" height="14" fill="#7b8794"/>')
        if w > 44:
            text = "cer liber" if z["inaltime"] is None else _n(z["inaltime"], " m", 2)
            out.append(f'<text x="{a + w / 2:.0f}" y="{top + (18 if h > 1 else 21):.0f}" text-anchor="middle" font-size="14" '
                       f'fill="#1b2430">{text}</text>')
        out.append(f'<text x="{a + w / 2:.0f}" y="{base + 28}" text-anchor="middle" font-size="14" font-weight="700" '
                   f'fill="{c}">{zones.index(z) + 1}</text>')
    for v in victims:
        out.append(f'<circle cx="{X(v["x"]):.0f}" cy="{base - 9}" r="8" fill="{TRIAGE.get(v.get("prioritate"), "#555")}" '
                   'stroke="#fff" stroke-width="2"/>')
    return "".join(out) + "</svg>"


def _plan(grid, path, found, exits) -> str:
    """Planul camerelor, așa cum le-a văzut robotul, cu drumul lui."""
    x0, y0, res, occ, free = grid
    nx, ny = len(occ), len(occ[0])
    k = 1000 / (nx * res)
    H = ny * res * k
    X, Y = (lambda x: (x - x0) * k), (lambda y: H - (y - y0) * k)  # noqa: E731
    out = [f'<svg viewBox="0 0 1000 {H:.0f}" role="img" aria-label="Planul camerelor"><rect width="1000" height="{H:.0f}" fill="#c9d0d8"/>']
    for cells, color in ((free, "#ffffff"), (occ, "#4d5966")):
        for i in range(nx):
            j = 0
            while j < ny:
                if cells[i][j]:
                    a = j
                    while j < ny and cells[i][j]:
                        j += 1
                    out.append(f'<rect x="{i * res * k:.1f}" y="{H - j * res * k:.1f}" width="{res * k + .5:.1f}" '
                               f'height="{(j - a) * res * k:.1f}" fill="{color}"/>')
                j += 1
    inside = [p for p in path if p[0] >= x0]
    pts = " ".join(f"{X(p[0]):.0f},{Y(p[1]):.0f}" for p in inside[::3])
    out.append(f'<polyline points="{pts}" fill="none" stroke="#1f6fd0" stroke-width="3" opacity=".45"/>')
    for e in exits:
        pts = " ".join(f"{X(p[0]):.0f},{Y(p[1]):.0f}" for p in e["drum"])
        out.append(f'<polyline points="{pts}" fill="none" stroke="{TRIAGE.get(e["prioritate"], "#555")}" stroke-width="6" '
                   'stroke-dasharray="14 8"/>')
    for r in found:
        x, y = X(r["x"]), Y(r["y"])
        if r["tip"].startswith("victima"):
            c = TRIAGE.get(r.get("prioritate"), "#555")
            out.append(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="17" fill="{c}" stroke="#fff" stroke-width="3"/><text x="{x:.0f}" '
                       f'y="{y + 6:.0f}" text-anchor="middle" font-size="18" font-weight="700" fill="#fff">{_e(r["tip"].split()[1])}</text>')
        else:
            anchor = "end" if x > 800 else "start"
            out.append(f'<text x="{x - 6 if x > 800 else x:.0f}" y="{y:.0f}" text-anchor="{anchor}" font-size="17" fill="#1b2430">{_e(r["tip"])}</text>')
    return "".join(out) + "</svg>"


def build(when: str, risk: dict, found: list[dict], path: list, grid, exits: list[dict], duration: float) -> str:
    victims = victims_in_order(found)
    zones = risk["zone"]
    measures: dict[str, list[int]] = {}  # fiecare măsură, cu zonele în care se aplică
    for i, z in sorted(enumerate(zones, 1), key=lambda k: -k[1]["puncte"]):
        for m in z["masuri"]:
            measures.setdefault(m, []).append(i)
    order = "".join(
        f'<li>{_tag((v.get("prioritate") or "necunoscută").upper(), TRIAGE.get(v.get("prioritate"), "#555"))} '
        f'<b>{_e(v["tip"].capitalize())}</b>, la x = {_n(v["x"], " m")}, y = {_n(v["y"], " m")}: {_e(v.get("motiv", "stare neevaluată"))}</li>'
        for v in victims)
    rows_v = "".join(
        f'<tr><td>{_e(v["tip"].capitalize())}</td><td>{_tag(v.get("prioritate") or "–", TRIAGE.get(v.get("prioritate"), "#555"))}</td>'
        f'<td>{"da, a bătut de " + str(v["batai"]) + " ori" if v.get("raspunde") and v.get("batai") else "da" if v.get("raspunde") else "nu"}</td>'
        f'<td>{str(v["respiratie"]) + "/min" if v.get("respiratie") else "neconfirmată"}</td>'
        f'<td>{_n(v["temperatura"], " °C", 0)}</td><td>{_e(v.get("lasat", "–"))}</td></tr>' for v in victims)
    rows_z = "".join(
        f'<tr><td><b>{i}</b></td><td class="zone">{_e(z["nume"])}<br><span class="muted">x {_n(z["x0"])} … {_n(z["x1"])} m</span></td>'
        f'<td>{_n(z["inaltime"], " m", 2)}</td><td>{_n(z["latime"], " m")}</td><td>{_e(z["pereti"] or "–")}</td>'
        f'<td>{_tag(z["risc"], COLORS[z["risc"]])}</td>'
        f'<td><ul>{"".join(f"<li>{_e(m)}</li>" for m in z["motive"]) or "<li>fără semne vizibile</li>"}</ul></td></tr>'
        for i, z in enumerate(zones, 1))
    others = [r for r in found if not r["tip"].startswith("victima")]
    rest = "".join(f'<p>{_e(r["tip"].capitalize())}: x = {_n(r["x"], " m")}, y = {_n(r["y"], " m")}, {_n(r["temperatura"], " °C", 0)}.</p>'
                   for r in others)
    return f"""<!DOCTYPE html><html lang="ro"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Raport TRACE pentru salvatori</title><style>{CSS}</style></head><body>
<header><div><h1>Raport pentru salvatori</h1><p>Robotul TRACE, {_e(when)}. Căutarea a durat {duration / 60:.0f} min.
Simulare, proiect studențesc: nu e un document oficial.</p></div></header><main>
<section class="first"><p><b>Risc la intrare: {_tag(risk["risc_general"], COLORS[risk["risc_general"]])}</b></p>
<p><b>Ordinea evacuării</b></p><ol>{order or "<li>nicio victimă găsită</li>"}</ol></section>
<h2>Înainte de intrare</h2><ul>{"".join(f"<li><b>{'Zona' if len(k) == 1 else 'Zonele'} {', '.join(map(str, sorted(k)))}:</b> {_e(m)}</li>" for m, k in measures.items())}</ul>
<p class="muted">{_e(risk["nota"])}</p>
<h2>Drumul, în secțiune</h2><div class="scroll">{_section(zones, path, victims)}</div>
<h2>Riscul pe zone</h2><div class="scroll"><table><tr><th>Nr.</th><th>Zona</th><th>Înălțime</th><th>Lățime</th><th>Sprijin</th><th>Risc</th>
<th>De ce</th></tr>{rows_z}</table></div>
<p>Stabilitate: {_e(risk["stabilitate"]["text"])}.</p>
<h2>Planul camerelor</h2><div class="scroll">{_plan(grid, path, found, exits)}</div>
<p class="muted">Alb = văzut liber, gri închis = obstacol, gri deschis = nevăzut. Linie albastră = drumul robotului; linie întreruptă = drumul propus până la fiecare victimă.</p>
<h2>Victimele</h2><div class="scroll"><table><tr><th>Cine</th><th>Prioritate</th><th>Răspunde</th><th>Respirație</th><th>Temperatură</th>
<th>Ce a lăsat robotul</th></tr>{rows_v}</table></div>{rest}
<p class="muted">Prioritatea urmează regulile START. Robotul nu declară niciodată decesul. Coordonatele sunt față de centrul blocului; x crește
spre interior.</p></main></body></html>"""



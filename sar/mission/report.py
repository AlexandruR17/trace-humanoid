"""Raportul pentru salvatori: document A4 într-un singur fișier HTML, cu fotografii, plan, secțiune, măsuri și jurnal."""
from __future__ import annotations

import html
import re

from ..perception.hazards import HAZARDS
from .risk import HAZARD_DO

COLORS = {"mediu": "#e0a100", "ridicat": "#d9581c", "foarte ridicat": "#b3161b"}
GAUGE = ("#2f8f4a", "#e0a100", "#b3161b")
TRIAGE = {"roșu": "#b3161b", "galben": "#e0a100"}

CSS = """
:root{color-scheme:light}*{box-sizing:border-box}
body{margin:0;background:#d5d9de;color:#14181d;font:14.5px/1.5 "Segoe UI",Arial,"Liberation Sans",sans-serif}
.page{max-width:860px;margin:24px auto;background:#fff;padding:44px 52px 40px;box-shadow:0 1px 8px rgba(0,0,0,.25)}
.top{display:flex;justify-content:space-between;gap:24px;border-bottom:3px double #1d2b45;padding-bottom:12px}
.top b{display:block;font-size:16px;letter-spacing:.04em;color:#1d2b45}.top div:last-child{text-align:right;white-space:nowrap}
h1{font-size:23px;text-align:center;margin:26px 0 2px;letter-spacing:.05em}.sub{text-align:center;margin:0 0 6px}
.mark{text-align:center;margin:10px 0 20px}.mark span{display:inline-block;border:2px solid #b3161b;color:#b3161b;font-weight:700;padding:2px 14px;letter-spacing:.1em}
h2{font-size:16px;margin:28px 0 8px;color:#1d2b45;border-bottom:1px solid #1d2b45;padding-bottom:3px}p{margin:6px 0}
h2,h3,.cap{break-after:avoid}.muted{color:#4d5866;font-size:13px}
table{border-collapse:collapse;width:100%}th,td{text-align:left;padding:6px 9px;border:1px solid #9aa4b0;vertical-align:top}
th{background:#e9edf2;font-weight:600}tr,figure,.victim{break-inside:avoid}.id th{width:200px}
.scroll{overflow-x:auto}.zone{white-space:nowrap}ul,ol{margin:4px 0;padding-left:20px}td ul{margin:0;padding-left:16px}
.tag{display:inline-block;color:#fff;border-radius:2px;padding:0 7px;font-weight:600;white-space:nowrap}
svg{display:block;width:100%;height:auto}svg.wide{min-width:600px}
figure{margin:0}figure .im{position:relative;border:1px solid #6c7683;background:#20262e;aspect-ratio:16/10;overflow:hidden}
figure img{display:block;width:100%;height:100%;object-fit:cover}.im svg{position:absolute;inset:0;height:100%}
figcaption{font-size:13px;margin-top:4px}.none{color:#cfd6de;display:flex;height:100%;align-items:center;justify-content:center;font-size:13px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px 16px}.victim{margin-top:16px}.victim h3{font-size:15px;margin:0 0 6px}
.victim table{margin-top:8px}.bar{position:relative;height:9px;background:#dde2e8;margin-top:4px;min-width:110px}.bar i{display:block;height:100%}.bar s{position:absolute;top:-2px;height:13px;width:2px;background:#14181d}
.log td:first-child{white-space:nowrap;width:84px;font-variant-numeric:tabular-nums}
.sign{display:grid;grid-template-columns:1fr 1fr 1fr;gap:26px;margin-top:22px;break-inside:avoid}.sign b{display:block}.sign i{display:block;border-bottom:1px solid #14181d;height:46px;margin-bottom:4px}
footer{margin-top:26px;border-top:1px solid #9aa4b0;padding-top:8px}
@media(max-width:640px){.page{padding:22px 16px;margin:0}.grid,.sign{grid-template-columns:1fr}.top{flex-wrap:wrap}.id th{width:120px}}
.log td,.log th{padding:3px 9px}
@page{size:A4;margin:15mm 14mm}
@media print{.keep{break-inside:avoid}.log td,.log th{padding:1.5px 8px}.sign{margin-top:12px}.sign i{height:34px}footer{margin-top:12px}body{background:#fff;font-size:11.5px}.page{margin:0;padding:0;max-width:none;box-shadow:none}*{-webkit-print-color-adjust:exact;print-color-adjust:exact}.scroll{overflow:visible}svg.wide{min-width:0}}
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
    out = [f'<svg class="wide" viewBox="0 0 1000 226" role="img" aria-label="Secțiune pe lungul drumului"><rect x="0" y="{base}" width="1000" '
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


def _plan(grid, path, found, exits, photos=()) -> str:
    """Planul camerelor, așa cum le-a văzut robotul, cu drumul lui."""
    x0, y0, res, occ, free = grid
    nx, ny = len(occ), len(occ[0])
    k = 1000 / (nx * res)
    H = ny * res * k
    X, Y = (lambda x: (x - x0) * k), (lambda y: H - (y - y0) * k)  # noqa: E731
    out = [f'<svg class="wide" viewBox="0 0 1000 {H:.0f}" role="img" aria-label="Planul camerelor"><rect width="1000" height="{H:.0f}" fill="#c9d0d8"/>']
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
    for i, p in enumerate(photos, 1):  # de unde a fost făcut fiecare cadru
        if x0 <= p["x"] <= x0 + nx * res and y0 <= p["y"] <= y0 + ny * res:
            x, y = X(p["x"]), Y(p["y"])
            out.append(f'<rect x="{x - 14:.0f}" y="{y - 11:.0f}" width="28" height="22" rx="3" fill="#1d2b45"/><text x="{x:.0f}" '
                       f'y="{y + 5:.0f}" text-anchor="middle" font-size="14" font-weight="700" fill="#fff">F{i}</text>')
    return "".join(out) + "</svg>"


def _say(m: str) -> str:
    """Mesajul din consolă, scris ca într-un document: majusculă, virgulă zecimală."""
    m = re.sub(r"\((-?[\d.]+), (-?[\d.]+)\)", r"(\1; \2)", m)
    m = re.sub(r"(\d)\.(\d)", r"\1,\2", m)
    return m[0].upper() + m[1:]


def _clock(t: float) -> str:
    return f"{int(t) // 60:02d}:{int(t) % 60:02d}"


def _gauges(zones) -> str:
    """Tabelul cu gaz, CO și radiații pe zone, cu aceleași bare ca pe ecranul operatorului."""
    def cell(q, v):
        return (f'<td>{_e(q.text(v))}<div class="bar"><i style="width:{100 * q.fill(v):.0f}%;background:{GAUGE[q.level(v)]}"></i>'
                '<s style="left:50%"></s><s style="left:85%"></s></div></td>')

    rows = "".join(f'<tr><td><b>{i}</b></td><td>{_e(z["nume"])}</td>{"".join(cell(q, z["pericole"][q.key]) for q in HAZARDS)}</tr>'
                   for i, z in enumerate(zones, 1) if z.get("pericole"))
    if not rows:
        return ""
    limits = "; ".join(f"{q.name.lower()} {q.warn:g} și {q.danger:g} {q.unit}" for q in HAZARDS)
    return (f'<div class="scroll"><table><tr><th>Nr.</th><th>Zona</th>{"".join(f"<th>{_e(q.name)}</th>" for q in HAZARDS)}</tr>{rows}</table>'
            f'</div><p class="muted">Liniile de pe bare sunt pragurile de atenție și de pericol: {_e(limits)}. Valori simulate.</p>')


def _image(src, mark=None, label="", alt="") -> str:
    if not src:
        return '<div class="im"><div class="none">cadru indisponibil</div></div>'
    over = ""
    if mark:  # colțuri în jurul sursei, ca pe un ecran de operator
        u, v = mark[0] * 160, mark[1] * 100
        a, b = 24, 15
        u, v = min(max(u, a + 2), 158 - a), min(max(v, b + 9), 98 - b)
        d = "".join(f"M{u + i * a:.1f} {v + j * (b - 6):.1f}V{v + j * b:.1f}H{u + i * (a - 7):.1f}" for i in (-1, 1) for j in (-1, 1))
        over = (f'<svg viewBox="0 0 160 100" preserveAspectRatio="none"><path d="{d}" fill="none" stroke="#ffd600" stroke-width="1"/>'
                f'<text x="{u - a:.1f}" y="{v - b - 2:.1f}" font-size="5.5" font-weight="700" fill="#ffd600" stroke="#14181d" stroke-width="1.2" paint-order="stroke">{_e(label)}</text></svg>')
    return f'<div class="im"><img src="{src}" alt="{_e(alt)}">{over}</div>'


def _shock(replica) -> str:
    if not replica:
        return ""
    moved = replica.get("deplasare_mm")
    text = "tavanul nu a putut fi măsurat după ea" if moved is None else f"deplasarea tavanului măsurată după ea: {moved:.0f} mm"
    roof = replica.get("acoperis_mm")
    if roof is not None:
        text += f"; a acoperișului, măsurată de dronă: {roof:.0f} mm"
    return f'<tr><th>Replică seismică</th><td>la {_clock(replica["t"])} de la start; {text}</td></tr>'


def equipment(d: dict) -> str:
    """Secțiunea „Echipament și senzori”, adăugată la sfârșitul misiunii."""
    e = d["erori"]
    rows = [("Baterie", f"{d['baterie']:.0f} % rămas, {d['consum']:.0f} Wh consumați"),
            ("Motoare", f"cel mult {d['motor_max']:.0f} °C; cel mai cald acum: {d['motor'].lower()}"),
            ("Localizare fără GPS", f"abatere {_n(e['fuziune'], ' m', 2)} după {d['drum']:.0f} m (doar encodere: {_n(e['encodere'], ' m', 2)}; doar IMU: {_n(e['imu'], ' m', 0)})"),
            ("Alunecări", str(d["alunecari"]))]
    if d["avans"]:
        rows.append(("Avertizare la replică", f"cu {_n(d['avans'], ' s')} înainte de zguduitură"))
    if d["inainte"] and d["dupa"]:
        rows.append(("Frecvența proprie a clădirii", f"{_n(d['inainte'], ' Hz')} înainte de replică, {_n(d['dupa'], ' Hz')} după: rigiditate mai mică"))
    return ('<section class="keep"><h2>Echipament și senzori</h2><table>' + "".join(f"<tr><th>{a}</th><td>{_e(b)}</td></tr>" for a, b in rows)
            + '</table><p class="muted">Parametrii motoarelor și ai bateriei sunt estimați.</p></section>')


def _ground(found) -> str:
    """Obstacolele de pe jos, recunoscute de robot cu camera de adâncime."""
    if not found:
        return ""
    count = {}
    for f in found:
        count[f["fel"]] = count.get(f["fel"], 0) + 1
    names = {"cărămidă": "bucăți cât o cărămidă", "bucată de beton": "bucăți de beton", "moloz": "bucăți de moloz"}
    text = ", ".join(f"{n} {names.get(k, k) if n > 1 else k}" for k, n in sorted(count.items()))
    return f"<tr><th>Obstacole pe jos</th><td>{_e(text)}; marcați locurile de călcare</td></tr>"


def _drone(drona) -> str:
    if not drona:
        return ""
    w = drona.get("slab")
    text = "fără locuri lăsate deasupra traseului" if not w else (
        f'lăsat cu {_n(w["adancime"], " m")} între x = {_n(w["x0"])} și {_n(w["x1"])} m')
    return f"<tr><th>Acoperișul, văzut de dronă</th><td>{text}</td></tr>"


def build(when, risk: dict, found: list[dict], path: list, grid, exits: list[dict], duration: float, photos: list[dict] = (),
          log: list[tuple[float, str]] = ()) -> str:
    """`when`: datetime; `photos`: din `Photos.collect`; `log`: (secunda, mesajul) din misiune."""
    victims = victims_in_order(found)
    zones = risk["zone"]
    number = {id(p): i for i, p in enumerate(photos, 1)}
    measures: dict[str, list[int]] = {}  # fiecare măsură, cu zonele în care se aplică
    for i, z in sorted(enumerate(zones, 1), key=lambda k: -k[1]["puncte"]):
        for m in z["masuri"]:
            measures.setdefault(m, []).append(i)
    first = list(HAZARD_DO.values())  # întâi aerul și radiațiile, apoi structura
    measures = dict(sorted(measures.items(), key=lambda k: first.index(k[0]) if k[0] in first else len(first)))

    def zone_of(x):
        near = min(enumerate(zones, 1), key=lambda k: max(k[1]["x0"] - x, x - k[1]["x1"], 0), default=None)
        return f"Zona {near[0]} ({near[1]['nume']})" if near else ""

    def figure(p, src, what, mark=None, label="") -> str:
        return (f'<figure>{_image(src, mark, label, what)}<figcaption><b>Foto F{number[id(p)]}.</b> {_e(what)}, '
                f'{_clock(p["t"])} de la start</figcaption></figure>')

    def heat(p) -> str:
        return (f'<figure>{_image(p["termic"], None, "", "imagine termică")}<figcaption><b>Foto F{number[id(p)]}, termic.</b> '
                "Galben = cald, violet = rece</figcaption></figure>")

    def tag(v):
        return _tag((v.get("prioritate") or "neevaluată").upper(), TRIAGE.get(v.get("prioritate"), "#555"))

    def card(i, v) -> str:
        p = next((p for p in photos if p["cheie"] == v["tip"]), None)
        pair = ""
        if p:
            pair = f'<div class="grid">{figure(p, p["color"], v["tip"].capitalize() + ", " + p["text"], p["semn"], v["tip"].upper())}{heat(p)}</div>'
        answer = "nu" if not v.get("raspunde") else f'da, a bătut de {v["batai"]} ori' if v.get("batai") else "da"
        breath = f'{v["respiratie"]}/min, mișcare a pieptului {_n(v.get("miscare_mm"), " mm", 0)}' if v.get("respiratie") else "neconfirmată"
        return (f'<div class="victim"><h3>2.{i}. {_e(v["tip"].capitalize())} {tag(v)}</h3>{pair}<table>'
                f'<tr><th>Poziție</th><td>x = {_n(v["x"], " m")}, y = {_n(v["y"], " m")}; {_e(zone_of(v["x"]))}</td>'
                f'<th>Răspunde</th><td>{answer}</td></tr><tr><th>Respirație</th><td>{breath}</td>'
                f'<th>Temperatură</th><td>{_n(v["temperatura"], " °C", 0)}</td></tr><tr><th>Motivul priorității</th>'
                f'<td>{_e(v.get("motiv", "stare neevaluată"))}</td><th>Lăsat lângă victimă</th><td>{_e(v.get("lasat", "–"))}</td></tr></table></div>')

    cards = "".join(card(i, v) for i, v in enumerate(victims, 1)) or "<p>Nu a fost găsită nicio victimă.</p>"
    rest = ""
    for r in found:
        if r["tip"].startswith("victima"):
            continue
        p = next((p for p in photos if p["cheie"] == r["tip"] and abs(p["x"] - r["x"]) < 4), None)
        rest += (f'<div class="victim"><h3>{_e(r["tip"].capitalize())}</h3><p>Sursă caldă la x = {_n(r["x"], " m")}, '
                 f'y = {_n(r["y"], " m")}, {_n(r["temperatura"], " °C", 0)}'
                 f'{": temperatura nu e de om, sursa a fost respinsă" if "fals" in r["tip"] else ""}.</p>'
                 + (f'<div class="grid">{figure(p, p["color"], p["text"].capitalize(), p["semn"], "RESPINS")}{heat(p)}</div>' if p else "") + "</div>")
    shots = "".join(figure(p, p["color"], f'{zone_of(p["x"])}: {p["text"][0].lower() + p["text"][1:]}') for p in photos
                    if p["cheie"] == "zona" and p["color"])
    rows_z = "".join(
        f'<tr><td><b>{i}</b></td><td class="zone">{_e(z["nume"])}<br><span class="muted">x {_n(z["x0"])} … {_n(z["x1"])} m</span></td>'
        f'<td>{_n(z["inaltime"], " m", 2)}</td><td>{_n(z["latime"], " m")}</td><td>{_e(z["pereti"] or "–")}</td>'
        f'<td>{_tag(z["risc"], COLORS[z["risc"]])}</td>'
        f'<td><ul>{"".join(f"<li>{_e(m)}</li>" for m in z["motive"]) or "<li>fără semne vizibile</li>"}</ul></td></tr>'
        for i, z in enumerate(zones, 1))
    steps = "".join(f"<tr><td>{_clock(t)}</td><td>{_e(_say(m))}</td></tr>" for t, m in log if m)
    order = "; ".join(f'{i}. {v["tip"]} ({v.get("prioritate") or "neevaluată"})' for i, v in enumerate(victims, 1)) or "–"
    sections = [
        ("Rezumat", f"""<table class="id"><tr><th>Risc la intrare</th><td>{_tag(risk["risc_general"].upper(), COLORS[risk["risc_general"]])}</td></tr>
<tr><th>Victime găsite</th><td>{len(victims)}</td></tr><tr><th>Ordinea evacuării</th><td>{_e(order)}</td></tr>
<tr><th>Stabilitate</th><td>{_e(risk["stabilitate"]["text"])}</td></tr>{_shock(risk.get("replica"))}{_drone(risk.get("drona"))}{_ground(risk.get("obstacole"))}</table>"""),
        ("Victime", cards + rest + '<p class="muted">Prioritatea urmează regulile START. Robotul nu declară niciodată decesul.</p>'),
        ("Măsuri înainte de intrare", "<ul>" + "".join(
            f"<li><b>{'Zona' if len(k) == 1 else 'Zonele'} {', '.join(map(str, sorted(k)))}:</b> {_e(m)}</li>" for m, k in measures.items())
         + "</ul>"),
        ("Starea clădirii, pe zone", f"""<div class="scroll">{_section(zones, path, victims)}</div><div class="scroll"><table>
<tr><th>Nr.</th><th>Zona</th><th>Înălțime</th><th>Lățime</th><th>Sprijin</th><th>Risc</th><th>Constatări</th></tr>{rows_z}</table></div>"""),
        ("Gaz, monoxid de carbon și radiații", gauges) if (gauges := _gauges(zones)) else None,
        ("Fotografii pe traseu", f'<div class="grid">{shots}</div>') if shots else None,
        ("Planul camerelor și drumul de acces", f"""<div class="scroll">{_plan(grid, path, found, exits, photos)}</div>
<p class="muted">Alb = văzut liber, gri închis = obstacol, gri deschis = nevăzut. Linie albastră = drumul robotului; linie întreruptă =
drumul propus până la fiecare victimă; F = locul fotografiei. Coordonatele sunt față de centrul blocului; x crește spre interior.</p>"""),
        ("Jurnalul misiunii", f'<table class="log"><tr><th>Timp</th><th>Eveniment</th></tr>{steps}</table>') if steps else None,
        ("Limitele evaluării", f'<p>{_e(risk["nota"])}</p><p>Răspunsul victimelor, respirația, distanțele, gazele și radiațiile provin din simulare.</p>'),
    ]
    body = "".join(f"<section><h2>{i}. {title}</h2>{text}</section>" for i, (title, text) in enumerate(filter(None, sections), 1))
    nr = when.strftime("TRACE-%Y%m%d-%H%M")
    return f"""<!DOCTYPE html><html lang="ro"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Raport {nr}</title><style>{CSS}</style></head><body><main class="page">
<div class="top"><div><b>PROIECT TRACE</b>Robot umanoid pentru căutare și salvare<br>Unitree G1</div>
<div>Nr. <strong>{nr}</strong><br>Data: {when.strftime("%d.%m.%Y")}<br>Ora: {when.strftime("%H:%M")}</div></div>
<h1>RAPORT DE RECUNOAȘTERE</h1><p class="sub">privind victimele și starea imobilului prăbușit</p>
<p class="mark"><span>EXERCIȚIU – SIMULARE</span></p>
<table class="id"><tr><th>Către</th><td>Comandantul intervenției, echipa de salvare</td></tr>
<tr><th>Obiectiv</th><td>Bloc de locuințe prăbușit parțial (cartier simulat)</td></tr>
<tr><th>Durata recunoașterii</th><td>{int(duration) // 60} min {int(duration) % 60} s</td></tr>
<tr><th>Mijloace folosite</th><td>cameră color, cameră termică, măsurători de distanță, microfoane, detector de gaze și radiații</td></tr></table>
{body}
<div class="sign"><div>Întocmit<i></i><b>Robotul TRACE</b>generat automat</div><div>Verificat<i></i><b>Operatorul robotului</b>nume, semnătură</div>
<div>Luat la cunoștință<i></i><b>Comandantul intervenției</b>nume, semnătură</div></div>
<footer class="muted">{nr}. Document generat într-un proiect studențesc. Nu este emis de IGSU și nu are valoare oficială.</footer>
</main></body></html>"""

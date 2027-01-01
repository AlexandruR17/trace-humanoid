"""Ce ar fi pățit un om în locul robotului: expunerea la gaz, CO și radiații, calculată pe drumul real al fiecăruia.

Ipoteza, spusă și pe ecran: fără robot, un salvator ar face aceeași căutare, pe același drum și în același timp. Apoi,
la fel ca acum, intră salvatorii la victime. Câmpurile de gaz, CO și radiații sunt cele din simulare.
"""
from __future__ import annotations

import html

from sar.perception.hazards import CO, GAS, RAD


class Exposure:
    """Adună expunerea unei persoane (sau a robotului) cât timp e în clădire."""

    def __init__(self, field):
        self.field = field
        self.inside = self.danger = self.low = self.dose = self.co = 0.0

    def add(self, x: float, y: float, dt: float):
        room = self.field.room(x)
        if room == "curtea":
            return
        gas, co, rad = self.field.at(x, y)
        self.inside += dt
        self.low += dt * (room in ("gol jos", "gol foarte jos", "fisura"))
        self.danger += dt * (gas >= GAS.warn or co >= CO.warn or rad >= RAD.warn)
        self.dose += rad * dt / 3600.0  # [µSv]
        self.co += co * dt / 60.0  # [ppm·min]


def summary(robot: Exposure, men: list[Exposure], victims: int, duration: float) -> dict:
    """Totalurile pentru oameni, cu și fără robot."""
    def total(key):
        return sum(getattr(m, key) for m in men)

    rows = []
    for key, name, unit, digits in (("inside", "Timp petrecut de oameni în clădire", "s", 0),
                                    ("danger", "din care cu gaz, CO sau radiații peste prag", "s", 0),
                                    ("low", "sub plăci instabile", "s", 0),
                                    ("co", "Monoxid de carbon respirat fără mască", "ppm·min", 0),
                                    ("dose", "Doză de radiații", "µSv", 2)):
        now = total(key)
        rows.append({"nume": name, "unitate": unit, "fara": round(now + getattr(robot, key), digits), "cu": round(now, digits)})
    return {"victime": victims, "durata": round(duration), "randuri": rows,
            "nota": "Fără robot: un salvator ar face aceeași căutare, pe același drum și în același timp. Valori din simulare."}


def number(x: float) -> str:
    return (f"{x:.2f}" if x != int(x) else f"{int(x)}").replace(".", ",")


def section(s: dict) -> str:
    """Secțiunea pentru raportul HTML."""
    rows = "".join(f'<tr><td>{html.escape(r["nume"])}</td><td>{number(r["fara"])} {r["unitate"]}</td>'
                   f'<td><b>{number(r["cu"])} {r["unitate"]}</b></td></tr>' for r in s["randuri"])
    return (f'<section class="keep"><h2>Câștigul pentru salvatori</h2><table><tr><th>Expunerea oamenilor</th><th>Fără robot</th><th>Cu TRACE</th></tr>{rows}'
            f'</table><p class="muted">{html.escape(s["nota"])}</p></section>')

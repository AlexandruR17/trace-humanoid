"""Rezumatul unui antrenament RSL-RL citit din fisierul TensorBoard (events.out.tfevents.*).

Util cand consola s-a inchis si logul final s-a pierdut. Afiseaza, pentru fiecare
termen, media ultimelor N puncte. Cu --compara, pune alaturi un al doilea antrenament.

Rulare (din C:\\dev\\IsaacLab):
    uv run --extra isaacsim python C:\\dev\\trace-humanoid\\isaac\\scripts\\rezumat_antrenament.py ^
        logs\\rsl_rl\\trace_g1_multimode\\2026-12-13_20-43-12 ^
        --compara logs\\rsl_rl\\trace_g1_multimode\\2026-12-04_23-01-05
"""

import argparse
import glob
import os

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def citeste(folder, ultimele):
    fisiere = sorted(glob.glob(os.path.join(folder, "events.out.tfevents.*")))
    if not fisiere:
        raise SystemExit(f"Nu exista events.out.tfevents.* in {folder}")
    rez, pasi, timp = {}, {}, None
    for f in fisiere:
        ea = EventAccumulator(f, size_guidance={"scalars": 0})
        ea.Reload()
        for tag in ea.Tags()["scalars"]:
            ev = ea.Scalars(tag)
            if not ev:
                continue
            vals = [e.value for e in ev[-ultimele:]]
            rez[tag] = sum(vals) / len(vals)
            pasi[tag] = ev[-1].step
            t = ev[-1].wall_time - ev[0].wall_time
            timp = t if timp is None else max(timp, t)
    return rez, pasi, timp


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder")
    p.add_argument("--compara", default=None)
    p.add_argument("--ultimele", type=int, default=10)
    a = p.parse_args()

    r1, s1, t1 = citeste(a.folder, a.ultimele)
    r2 = s2 = t2 = None
    if a.compara:
        r2, s2, t2 = citeste(a.compara, a.ultimele)

    print(f"\nAntrenament: {a.folder}")
    print(f"Ultima iteratie: {max(s1.values())}, durata ~{t1 / 60:.1f} min")
    if r2 is not None:
        print(f"Comparat cu:  {a.compara} (ultima iteratie {max(s2.values())}, ~{t2 / 60:.1f} min)")
    print(f"Valori = media ultimelor {a.ultimele} puncte\n")

    tags = sorted(set(r1) | set(r2 or {}))
    w = max(len(t) for t in tags)
    cap = f"{'termen':<{w}}  {'acesta':>10}" + (f"  {'comparat':>10}" if r2 is not None else "")
    print(cap)
    print("-" * len(cap))
    for t in tags:
        v1 = f"{r1[t]:10.4f}" if t in r1 else f"{'-':>10}"
        line = f"{t:<{w}}  {v1}"
        if r2 is not None:
            v2 = f"{r2[t]:10.4f}" if t in r2 else f"{'-':>10}"
            line += f"  {v2}"
        print(line)


if __name__ == "__main__":
    main()

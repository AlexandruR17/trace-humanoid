"""Graficele din README, din valorile notate în docs/antrenamente.md (log-urile rsl_rl de la final de antrenament).

Rulare: python scripts/grafice_antrenamente.py  ->  results/media/grafic_*.png (română) și chart_*.png (engleză)
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "results", "media")
SERIES = ["#257de0", "#f47230", "#00b894"]  # sloturile 1–3 ale paletei categoriale (validate)
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.titlecolor": TEXT, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 100,
})


def label_bars(ax, bars, fmt):
    for b in bars:
        ax.annotate(fmt(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()), xytext=(0, 3),
                    textcoords="offset points", ha="center", va="bottom", fontsize=9, color=TEXT)


def grouped(ax, groups, series, values, colors, fmt, ylim):
    n = len(series)
    w = 0.8 / n
    for i, (name, vals, c) in enumerate(zip(series, values, colors)):
        xs = [g + (i - (n - 1) / 2) * w for g in range(len(groups))]
        bars = ax.bar(xs, vals, w * 0.92, color=c, label=name)  # spațiu între bare
        label_bars(ax, bars, fmt)
    ax.set_xticks(range(len(groups)), groups)
    ax.set_ylim(*ylim)
    ax.grid(axis="x", visible=False)


LABELS = {
    "ro": {
        "rew": "MultiMode v1: recompensa medie", "it": "iterație",
        "err": "MultiMode v1: eroarea înălțimii bazinului [cm]",
        "note1": "Puncte notate din log-ul rsl_rl (4096 de roboți în paralel, 3000 de iterații, 1 h 15 min).",
        "f1": "grafic_multimode_v1.png", "f2": "grafic_versiuni.png",
        "cg": ["viteză", "rotire", "trunchi ridicat"], "cs": ["v2 (plat)", "v3 (+pornire în picioare)", "v4 (+moloz)"],
        "ct": "Crawl: recompense față de maxim", "sg": ["ridicare", "bazin vertical", "timp în picioare"],
        "ss": ["v1 (300 N·m)", "v2 (cupluri reale)"], "st": "StandUp: recompense față de maxim",
        "mv": ["v1\n(300 N·m)", "v2\n(cupluri reale)"], "mt1": "MultiMode: eroarea înălțimii bazinului [cm]",
        "mt2": "MultiMode: episoade încheiate prin cădere [%]",
        "note2": "Valori de la finalul fiecărui antrenament (log rsl_rl). Detalii: docs/antrenamente.md.",
    },
    "en": {
        "rew": "MultiMode v1: mean reward", "it": "iteration",
        "err": "MultiMode v1: base height error [cm]",
        "note1": "Points taken from the rsl_rl log (4096 robots in parallel, 3000 iterations, 1 h 15 min).",
        "f1": "chart_multimode_v1.png", "f2": "chart_versions.png",
        "cg": ["velocity", "turning", "torso lifted"], "cs": ["v2 (flat)", "v3 (+standing start)", "v4 (+rubble)"],
        "ct": "Crawl: rewards as share of maximum", "sg": ["rising", "pelvis upright", "time standing"],
        "ss": ["v1 (300 N·m)", "v2 (real torques)"], "st": "StandUp: rewards as share of maximum",
        "mv": ["v1\n(300 N·m)", "v2\n(real torques)"], "mt1": "MultiMode: base height error [cm]",
        "mt2": "MultiMode: episodes ended by a fall [%]",
        "note2": "Values at the end of each training run (rsl_rl log). Details: docs/antrenamente.md.",
    },
}


def make(L):
    # --- 1. evoluția antrenamentului MultiMode v1 (puncte din jurnal)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.8))
    it = [58, 301, 1040, 2800, 2999]
    rew = [-4.38, 4.19, 7.42, 20.5, 23.19]
    a.plot(it, rew, color=SERIES[0], lw=2, marker="o", ms=7)
    a.set_title(L["rew"])
    a.set_xlabel(L["it"])
    a.annotate(f"{rew[-1]:.1f}", (it[-1], rew[-1]), xytext=(-8, 6), textcoords="offset points", ha="right", color=TEXT)
    it2 = [58, 301, 712, 1040, 2800, 2999]
    err = [59, 12, 10.8, 9.4, 6.0, 4.7]
    b.plot(it2, err, color=SERIES[0], lw=2, marker="o", ms=7)
    b.set_title(L["err"])
    b.set_xlabel(L["it"])
    b.annotate(f"{err[-1]:.1f} cm", (it2[-1], err[-1]), xytext=(-8, 8), textcoords="offset points", ha="right", color=TEXT)
    fig.text(0.01, 0.01, L["note1"],
             fontsize=9, color=TEXT2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(OUT, L["f1"]), dpi=150)

    # --- 2. comparația versiunilor
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.5))
    pct = lambda v: f"{v * 100:.0f}%"  # noqa: E731
    grouped(axs[0, 0], L["cg"], L["cs"],
            [[1.40 / 1.5, 0.94, 1.00], [1.35 / 1.5, 0.88, 0.87], [1.22 / 1.5, 0.80, 0.87]], SERIES, pct, (0, 1.15))
    axs[0, 0].set_title(L["ct"])
    axs[0, 0].legend(loc="upper center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, -0.08))
    grouped(axs[0, 1], L["sg"], L["ss"],
            [[1.95 / 2, 0.96, 1.91 / 2], [1.92 / 2, 0.95, 1.86 / 2]], SERIES[:2], pct, (0, 1.15))
    axs[0, 1].set_title(L["st"])
    axs[0, 1].legend(loc="upper center", ncol=2, fontsize=9, bbox_to_anchor=(0.5, -0.08))
    bars = axs[1, 0].bar(L["mv"], [4.5, 2.5], 0.5, color=SERIES[0])
    label_bars(axs[1, 0], bars, lambda v: f"{v:.1f} cm")
    axs[1, 0].set_title(L["mt1"])
    axs[1, 0].set_ylim(0, 5.5)
    axs[1, 0].grid(axis="x", visible=False)
    bars = axs[1, 1].bar(L["mv"], [2.4, 1.9], 0.5, color=SERIES[0])
    label_bars(axs[1, 1], bars, lambda v: f"{v:.1f}%")
    axs[1, 1].set_title(L["mt2"])
    axs[1, 1].set_ylim(0, 3)
    axs[1, 1].grid(axis="x", visible=False)
    for ax in axs.flat:
        ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0)
    fig.text(0.01, 0.01, L["note2"],
             fontsize=9, color=TEXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 1), h_pad=3)
    fig.savefig(os.path.join(OUT, L["f2"]), dpi=150)


for lang in LABELS:
    make(LABELS[lang])
print("grafice salvate în", os.path.abspath(OUT))

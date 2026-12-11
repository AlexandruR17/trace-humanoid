# TRACE: umanoid autonom pentru căutare și salvare după cutremur

**TRACE** = *Thermal-acoustic Rescue Autonomous Crawling Explorer*

Proiect la Sisteme Mecatronice Avansate. Robot: Unitree G1 în NVIDIA Isaac Sim 6.2 / Isaac Lab 3.0.

Robotul intră într-o clădire prăbușită, o cartografiază, alege modul de deplasare
(mers / ghemuit / în patru labe) după spațiul liber, se ridică singur după o cădere,
localizează supraviețuitorii cu o cameră termică simulată și cu o matrice de microfoane,
își gestionează bateria și temperatura motoarelor și se întoarce la ieșire.

![Demo offline: misiunea completă](results/demo_mission.png)

Instalarea Isaac Lab pe Windows: vezi [INSTALARE.md](INSTALARE.md).

## Structura

```
sar/                        # modulele sistemului (Python pur, testate, fără Isaac)
  config.py                 # parametrii robotului și ai modurilor de locomoție
  mechatronics/
    motor_thermal.py        # model electro-termic al motoarelor (2 noduri) + derating
    battery.py              # bilanț energetic și baterie
  perception/
    thermal_camera.py       # cameră termică simulată din segmentare + adâncime; detector clasic
    acoustic.py             # GCC-PHAT, direcția sursei (DOA), triangulare
  navigation/
    elevation_map.py        # hartă 2.5D cu sol + tavan
    traversability.py       # ce mod de deplasare cere fiecare celulă
    planner.py              # A* multi-mod (celulă, mod) + urmăritor de traseu (pure pursuit)
    grid_navigation.py      # adaptor hartă -> planificator -> misiune
  mission/
    state_machine.py        # managerul de misiune (explorare, investigare, confirmare, întoarcere, siguranță)
scripts/
  demo_offline.py           # misiunea completă într-o lume 2.5D simplă (fără Isaac)
tests/                      # teste unitare (pytest)
isaac/                      # mediile Isaac Lab (pachetul trace_isaac) și misiunea în Isaac, vezi isaac/README.md
  trace_isaac/tasks/        # multimode (mers + ghemuit), standup (ridicare), crawl (patru labe), mission (harta)
  scripts/trace_mission.py  # misiunea completă în Isaac: comută singur cele trei politici
docs/antrenamente.md        # jurnalul tuturor antrenamentelor și testelor de misiune (configurații, rezultate, imagini)
results/                    # grafice, jurnale și cadre din clipuri
```

## Rulare (Windows, fără Isaac)

Din cmd, în folderul proiectului (orice Python 3.10+). Instalarea Isaac Lab: vezi `INSTALARE.md`:

```bat
pip install numpy matplotlib pytest
python -m pytest -q
python scripts\demo_offline.py
```

Demo-ul scrie `results\demo_mission.png` și `results\demo_log.txt`.
Opțiuni: `--seed 3` (altă clădire), `--soc 0.15` (baterie puțină: testează întoarcerea),
`--ambient 45` (mediu fierbinte: testează pauza termică).

## Ce e real și ce e simulat simplificat în demo-ul offline

| Componentă | În demo-ul offline | În Isaac Sim |
|---|---|---|
| Hartă, traversabilitate, A*, misiune | modulele reale | aceleași module |
| Localizare acustică | modulul real (semnale simulate) | același modul, poziții din Isaac |
| Model termic, baterie | modulele reale | aceleași, cu cuplurile reale din fizică |
| Mișcarea robotului | cinematică (punct pe hartă) | politica RL pe G1 |
| Cupluri în articulații | profiluri sintetice pe mod | cuplurile din simulatorul fizic |
| Detecție termică | geometrică (distanță, câmp vizual) | cameră termică simulată + YOLO |
| LiDAR | raze 2D | RayCaster / RTX LiDAR |

## Stadiul proiectului (11 decembrie 2026)

### Gata

**Partea offline** (Python pur, fără Isaac): modelul termic al motoarelor, bateria, camera termică simulată,
localizarea acustică, harta 2.5D cu tavan, traversabilitatea, planificatorul A* multi-mod și managerul de
misiune. Toate au teste unitare, iar demo-ul offline rulează misiunea cap-coadă.

**Politicile RL în Isaac Lab** (robotul G1 cu cuplurile reale ale motoarelor):

| Politică | Ce face | Versiunea curentă |
|---|---|---|
| MultiMode | mers în picioare și ghemuit sub tavane joase | v2 |
| StandUp | ridicare de pe burtă, de pe spate sau de pe o parte | v2 |
| Crawl | deplasare în patru labe sub 0.65 m, pe moloz, cu pornire din mers | v4 |

Detaliile fiecărui antrenament sunt în [docs/antrenamente.md](docs/antrenamente.md).

**Harta misiunii:** un cartier în stil bucureștean (blocuri P+4 și P+10, bulevard, mașini, pompieri, ambulanță)
cu un bloc P+4 prăbușit „în clătite”. Traseul are o placă la 1.15 m, un gol de 0.75 m și o cameră cu victima.

**Misiunea în Isaac** (`isaac/scripts/trace_mission.py`): robotul își alege singur unul dintre cele 4 moduri:

| Mod | Când | Politică |
|---|---|---|
| 1. Mers | spațiu liber ≥ 1.45 m | MultiMode |
| 2. Ghemuit | 1.0–1.45 m | MultiMode |
| 3. În patru labe | < 1.0 m | Crawl |
| 4. Ridicare după cădere | în picioare dacă are loc, altfel în patru labe | StandUp / Crawl |

Camera are mai multe moduri (din spate, lateral, de sus, bloc în secțiune) și lanternă.

### În lucru

- **MultiMode v3**: sub placa de 1.15 m robotul înaintează încă în genunchi. v3 penalizează genunchii pe sol
  și brațele ridicate, ca mersul ghemuit să se facă pe tălpi.
- **Testul complet al misiunii** cu Crawl v4 și MultiMode v3: intrare în bloc, ghemuit, patru labe, ridicare
  în cameră, victimă găsită. Testele de până acum (M1–M5) și corecturile lor sunt în `docs/antrenamente.md`.

### Urmează

1. Misiunea cap-coadă fără căderi, înregistrată (clip + jurnal CSV).
2. Modelul termic al motoarelor și bateria alimentate cu cuplurile reale din Isaac, în timpul misiunii.
3. Camera termică în Isaac (Replicator) și date sintetice pentru detecția victimelor; detector YOLO termic/RGB.
4. Localizarea acustică cu pozițiile din Isaac.
5. Rețeaua de traversabilitate și planificatorul A* în locul traseului fix din script.
6. Sim-to-sim: politicile exportate (ONNX) rulate în alt simulator fizic.
7. Experimente, clipul final și raportul.

## Plan (dec 2026 – ian 2027)

| Săpt. | Livrabil | Stare |
|---|---|---|
| 1 (1–7 dec) | Instalare, G1 merge pe teren plat/accidentat, proiect propriu Isaac Lab | gata |
| 2 (8–14 dec) | Politica RL multi-mod (comandă înălțime bazin, tavane joase, height scan); politicile de târâre și ridicare; harta și misiunea în Isaac | aproape gata (MultiMode v3, testul complet) |
| 3 (15–21 dec) | Model de actuator + termic + baterie în Isaac | urmează |
| 4 (22–28 dec) | Date sintetice (Replicator), camera termică în Isaac | urmează |
| 5 (29 dec–4 ian) | YOLO termic/RGB, rețeaua de traversabilitate, planificatorul în misiunea din Isaac | urmează |
| 6 (5–10 ian) | Sim-to-sim (PhysX ↔ Newton/MuJoCo-Warp), experimente, video, raport | urmează |

Politicile de târâre și ridicare, planificate inițial în săptămâna 3, și scena clădirii prăbușite, din
săptămâna 4, sunt deja făcute.

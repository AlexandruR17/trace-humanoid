# TRACE: umanoid autonom pentru căutare și salvare după cutremur

**TRACE** = *Thermal-acoustic Rescue Autonomous Crawling Explorer*

Proiect la Sisteme Mecatronice Avansate. Robot: Unitree G1 în NVIDIA Isaac Sim 6.2 / Isaac Lab 3.0.

Robotul intră într-o clădire prăbușită, o cartografiază, alege modul de deplasare
(mers / ghemuit / târâre) după spațiul liber, localizează supraviețuitorii cu o
cameră termică simulată și cu o matrice de microfoane, își gestionează bateria și
temperatura motoarelor și se întoarce la ieșire.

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
isaac/                      # mediile Isaac Lab (pachetul trace_isaac): TRACE-G1-MultiMode, vezi isaac/README.md
results/                    # grafice și jurnale generate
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

## Plan (dec 2026 – ian 2027)

| Săpt. | Livrabil |
|---|---|
| 1 (1–7 dec) | Instalare, G1 merge pe teren plat/accidentat, proiect propriu Isaac Lab |
| 2 (8–14 dec) | Politica RL multi-mod (comandă înălțime bazin, tavane joase, height scan) |
| 3 (15–21 dec) | Model de actuator + termic + baterie în Isaac; politica de târâre; politica de ridicare |
| 4 (22–28 dec) | Scena clădirii prăbușite (generată prin fizică) + date sintetice (Replicator) |
| 5 (29 dec–4 ian) | YOLO termic/RGB, rețeaua de traversabilitate, integrarea misiunii în Isaac |
| 6 (5–10 ian) | Sim-to-sim (PhysX ↔ Newton/MuJoCo-Warp), experimente, video, raport |

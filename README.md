<div align="center">

# TRACE · Humanoid Search & Rescue on NVIDIA Isaac

### Umanoid autonom pentru căutare și salvare după cutremur, pe NVIDIA Isaac

**T**hermal-acoustic **R**escue **A**utonomous **C**rawling **E**xplorer

[![NVIDIA Isaac Sim](https://img.shields.io/badge/NVIDIA-Isaac%20Sim%206.2-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](https://developer.nvidia.com/isaac/sim)
[![NVIDIA Isaac Lab](https://img.shields.io/badge/NVIDIA-Isaac%20Lab%203.0-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](https://isaac-sim.github.io/IsaacLab/)
[![PhysX](https://img.shields.io/badge/NVIDIA-PhysX%205-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](https://developer.nvidia.com/physx-sdk)
<br>
[![Unitree G1](https://img.shields.io/badge/Robot-Unitree%20G1-1f1f1f?style=for-the-badge)](https://www.unitree.com/g1)
[![RSL-RL PPO](https://img.shields.io/badge/RL-RSL--RL%20PPO-ee4c2c?style=for-the-badge&logo=pytorch&logoColor=white)](https://github.com/leggedrobotics/rsl_rl)
[![Python](https://img.shields.io/badge/Python-3-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![GPU](https://img.shields.io/badge/GPU-RTX%205080-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](#hardware-și-software)

*Proiect la disciplina **Sisteme Mecatronice Avansate** · 2026–2027*

**[🇬🇧 English version](README.en.md)**

<img src="results/media/hero_misiune.jpg" width="85%" alt="Unitree G1 intră ghemuit sub placa prăbușită a blocului">

*Unitree G1 intră ghemuit sub placa prăbușită a unui bloc P+4 (NVIDIA Isaac Sim, randare RTX).*

</div>

---

## Cuprins

1. [Ce face robotul](#ce-face-robotul)
2. [Cele patru moduri de deplasare](#cele-patru-moduri-de-deplasare)
3. [Arhitectura sistemului](#arhitectura-sistemului)
4. [Scena: un bloc prăbușit într-un cartier din București](#scena-un-bloc-prăbușit-într-un-cartier-din-bucurești)
5. [Antrenamentele RL, cu dovezi foto și video](#antrenamentele-rl-cu-dovezi-foto-și-video)
6. [Testele misiunii complete](#testele-misiunii-complete)
7. [Partea offline: mecatronică, percepție, navigație](#partea-offline-mecatronică-percepție-navigație)
8. [Hardware și software](#hardware-și-software)
9. [Structura proiectului](#structura-proiectului)
10. [Rulare](#rulare)
11. [Stadiu și plan](#stadiu-și-plan)

---

## Ce face robotul

După un cutremur, golurile dintr-un bloc prăbușit sunt prea joase și prea instabile pentru salvatori.
TRACE trimite înăuntru un robot umanoid care:

- **intră în clădire** și își alege singur modul de deplasare după cât spațiu liber are deasupra;
- **se ridică singur** după o cădere, în picioare dacă are loc sau în patru labe dacă e sub o placă;
- **găsește supraviețuitorii** cu o cameră termică simulată și cu o matrice de microfoane;
- **își supraveghează motoarele și bateria** (model electro-termic, bilanț energetic) și se întoarce la timp.

Totul rulează în **NVIDIA Isaac Sim / Isaac Lab**, cu robotul **Unitree G1** (37 de articulații) simulat
fizic în PhysX. Fiecare articulație are limitele reale de cuplu ale motoarelor. Mersul, mersul ghemuit și
ridicarea după cădere sunt **politici de rețele neuronale antrenate prin învățare prin întărire** (PPO), cu
4096 de roboți simulați în paralel pe placa video. Mersul în patru labe folosește **traiectorii calculate**:
cinematică inversă și optimizare în MuJoCo, fără antrenament.

<div align="center">

| 🧠 Politici RL antrenate | ⏱️ Timp total de antrenament | 🤖 Pași de simulare | 🧪 Teste de misiune |
|:---:|:---:|:---:|:---:|
| **3** (13 versiuni) | **~14 h 20 min** pe GPU | **~2.56 miliarde** | **11** (M1–M11), toate documentate |

</div>

---

## Cele patru moduri de deplasare

Robotul își alege singur modul după spațiul liber, calculat din geometria scenei: cea mai joasă placă
deasupra lui și până la 1.6 m în față.

| | Mod | Când | Controlul | Dovadă |
|:---:|---|---|---|:---:|
| **1** | **Mers** | spațiu liber ≥ 1.45 m | MultiMode | <img src="results/media/misiune_m4_trecere.gif" width="260"> |
| **2** | **Ghemuit** | 1.0 – 1.45 m | MultiMode (bazinul coboară după tavan) | <img src="results/media/misiune_m1_intrare.gif" width="260"> |
| **3** | **În patru labe** | < 1.0 m | traiectorii calculate; Crawl pentru redresare | <img src="results/media/crawl_v2.gif" width="260"> |
| **4** | **Ridicare după cădere** | după spațiu: în picioare dacă are loc, altfel în patru labe | StandUp / Crawl | <img src="results/media/standup_v2.gif" width="260"> |

```mermaid
stateDiagram-v2
    direction LR
    [*] --> MERS
    MERS --> GHEMUIT: liber < 1.45 m
    GHEMUIT --> MERS: liber ≥ 1.50 m
    MERS --> PATRU_LABE: liber < 1.0 m (oprire 1 s)
    GHEMUIT --> PATRU_LABE: liber < 1.0 m (oprire 1 s)
    MERS --> RIDICARE: cădere, are loc
    GHEMUIT --> RIDICARE: cădere, are loc
    GHEMUIT --> PATRU_LABE: cădere sub placă
    PATRU_LABE --> RIDICARE: cer liber 2 s / răsturnat cu loc
    RIDICARE --> MERS: în picioare 1 s
    RIDICARE --> PATRU_LABE: tavan jos
    MERS --> GASIT: victimă la 1.3 m
    PATRU_LABE --> GASIT: victimă la 1.3 m
    GASIT --> [*]
```

---

## Arhitectura sistemului

```mermaid
flowchart LR
    subgraph SIM["NVIDIA Isaac Sim 6.2 · PhysX 5 · RTX"]
        G1["Unitree G1<br/>37 articulații<br/>cupluri reale"]
        SCENE["Bloc P+4 prăbușit<br/>+ cartier București"]
        SENS["Senzori<br/>IMU · scaner sol · scaner tavan<br/>contacte"]
    end
    subgraph POL["Politici RL (PyTorch, exportate .pt / .onnx)"]
        MM["MultiMode<br/>mers + ghemuit"]
        SU["StandUp<br/>ridicare"]
        CR["Crawl<br/>redresare în patru labe"]
    end
    QG["Traiectorii calculate<br/>coborâre · patru labe · ridicare"]
    subgraph BRAIN["Misiunea TRACE"]
        FSM["Automat de stări<br/>4 moduri"]
        CLR["Spațiu liber<br/>din geometrie"]
        NAV["Navigație<br/>hartă 2.5D · A* multi-mod"]
        PER["Percepție<br/>cameră termică · acustică"]
        MEC["Mecatronică<br/>termic motoare · baterie"]
    end
    SENS --> MM & SU & CR
    SCENE --> CLR --> FSM
    FSM -->|alege modul| MM & SU & CR & QG
    MM & SU & CR & QG -->|ținte articulații 50 Hz| G1
    NAV -.-> FSM
    PER -.-> FSM
    MEC -.-> FSM
```

Liniile punctate sunt modulele care există și sunt testate offline și care urmează să fie legate de
misiunea din Isaac (vezi [Stadiu și plan](#stadiu-și-plan)).

---

## Scena: un bloc prăbușit într-un cartier din București

<div align="center">
<img src="results/media/misiune_sub_placa.jpg" width="85%" alt="Robotul sub placa prăbușită, cu lanterna aprinsă">

*Patru momente din primul test: intrarea sub placă, apoi înaintarea în întuneric, cu lanterna robotului.*
</div>

**Cartierul** (`isaac/trace_isaac/tasks/mission/city.py`) e generat procedural:

- blocuri P+4 și P+10 cu balcoane (multe închise cu geam), aparate de aer condiționat, intrări de scară,
  camere ale liftului;
- un bloc-turn, un bulevard cu 2 × 2 benzi, o stradă laterală, mașini parcate, copaci și stâlpi;
- la intervenție, o autospecială de pompieri și o ambulanță.

**Zona de intervenție** (`site.py`) e un tronson de bloc P+4 prăbușit „în clătite”, cu 70 de bucăți mari de
moloz în jur și 80 de bucăți mici împrăștiate, inclusiv pe traseu:

| x față de start | Zonă | Spațiu liber | Mod |
|---|---|---|---|
| 0 – 5.5 m | curtea blocului, moloz | cer liber | 1. mers |
| 5.5 – 11.5 m | intrarea și golul sub placa etajului 1 | 1.15 m | 2. ghemuit |
| ~11 m | înainte de golul jos | 0.75 m în față | oprire 1 s, apoi 3. patru labe |
| 11.5 – 16.5 m | fisură, apoi gol foarte strâmt | 0.75 m | 3. patru labe |
| 16.5 – 24.5 m | camera rămasă întreagă la parter | 2.3 m | 4. ridicare, apoi 1. mers |

| 24.7 – 29.5 m | camera a doua, după un perete rupt | 2.3 m | 1. mers |

În camere sunt **două victime** (una conștientă, care bate în moloz, și una inconștientă) și un **calorifer cald**, ca sursă
falsă. Robotul nu știe unde sunt: ascultă, își face harta din adâncime, verifică fiecare sursă caldă și scrie un raport.
Vorbește cu victimele, le măsoară respirația, le lasă un pachet de ajutor sau o lumină, apoi trimite salvatorilor drumul și riscul
clădirii pe zone. Abia după raport intră salvatorii. (Partea aceasta e verificată în afara Isaac; vezi M14 în `docs/antrenamente.md`.)

**Camera** din simulare urmărește robotul din spate, din lateral sau de sus. Coboară singură sub plăci,
poate arăta blocul în secțiune și are o lanternă (tastele `C`, `1`, `2`, `3`, `V`, `L`).

---

## Antrenamentele RL, cu dovezi foto și video

Toate politicile sunt antrenate cu **PPO (RSL-RL)** în Isaac Lab, pe **4096 de roboți în paralel**, cu o
rețea MLP [512, 256, 128] (ELU) pentru actor și pentru critic, la 50 Hz. Fiecare versiune pornește de la
cea anterioară (fine-tuning). Jurnalul complet, cu configurațiile, tabelele de valori și observațiile, e în
**[docs/antrenamente.md](docs/antrenamente.md)**.

| # | Politică | Versiune | Ce s-a schimbat | Iterații | Durată | Rezultat |
|---|---|---|---|---:|---:|---|
| A1 | MultiMode | v1 | mers + ghemuit sub tavane joase, comandă de înălțime | 3000 | 1 h 15 min | eroare înălțime 4.7 cm |
| A2 | StandUp | v1 | ridicare de pe burtă, spate, lateral | 3000 | 1 h 10 min | ~95% din timp în picioare, dar sărituri |
| A3 | StandUp | v2 | cupluri reale, fără sărituri | +1500 | 35 min | ridicare pe genunchi și mâini, ~2 s |
| A4 | Crawl | v1 | târâre sub 0.65 m | 3000 | 1 h 25 min | alunecă pe burtă (exploatarea recompensei) |
| A5 | Crawl | v2 | corp ridicat, contact cu burta penalizat | 3000 | 1 h 43 min | **mers în patru labe** |
| A6 | Crawl | v3 | pornire și din picioare | +1500 | 47 min | coboară în patru labe în ~1.5 s |
| A7 | MultiMode | v2 | robotul cu cupluri reale | +1500 | 65 min | eroare înălțime 2.5 cm |
| A8 | Crawl | v4 | moloz pe teren + pornire din mers | +1500 | 48 min | 81% din viteza maximă pe moloz |
| A9 | MultiMode | v3 | mers ghemuit pe tălpi, nu în genunchi | +1500 | 68 min | genunchi pe sol ~0.2% din timp, brațe −23% |
| A10 | Crawl | v5 | patru labe cu umerii și capul sus | +2000 | 86 min | umerii sus 94% din timp, viteză 55% din maxim |
| A11 | StandUp | v3 | ridicare lentă (max 0.4 m/s) | +1500 | 45 min | la fel de sigură (~93% în picioare), mișcări mai calme |
| A12 | Crawl | v6 | coborâre prin îngenunchere | +1500 | ~68 min | nu mai cade pe spate, dar stă mult pe loc |
| A13 | Crawl | v7 | genunchii jos | +1500 | 66 min | postură bună, dar în misiune rămâne pe loc (M8) |

De la v5, recompensele de postură au făcut statul pe loc mai avantajos decât mersul. În loc de încă un antrenament,
mersul în patru labe a fost înlocuit cu traiectorii calculate (A15 în jurnal). Verificarea în MuJoCo: 35 din 40 de
treceri complete pe sub placa de 0.75 m și 80 din 80 de ridicări.

### Evoluția învățării

<div align="center">
<img src="results/media/grafic_multimode_v1.png" width="90%" alt="Curba de învățare MultiMode v1">
<br><br>
<img src="results/media/grafic_versiuni.png" width="90%" alt="Comparația versiunilor">
</div>

### Ridicarea după cădere (StandUp)

| v1: cupluri de 300 N·m | v2: cuplurile reale ale G1 |
|:---:|:---:|
| <img src="results/media/standup_v1.gif" width="400"> | <img src="results/media/standup_v2.gif" width="400"> |
| se ghemuiește și sare exploziv în picioare | se sprijină pe genunchi și mâini, apoi se ridică fără fază de zbor |

<div align="center">
<img src="results/standup_v2_secventa.jpg" width="85%" alt="Secvența de ridicare v2">

*StandUp v2: secvența completă de ridicare de pe sol.*
</div>

### De la alunecare pe burtă la mers în patru labe (Crawl)

| v1: alunecare pe burtă | v2: „mers de urs” | v3: din picioare în patru labe |
|:---:|:---:|:---:|
| <img src="results/media/crawl_v1.gif" width="270"> | <img src="results/media/crawl_v2.gif" width="270"> | <img src="results/media/crawl_v3_din_picioare.gif" width="270"> |
| politica a găsit o scurtătură: se împinge cu brațele, cu un picior în aer | burta penalizată, trunchiul recompensat dacă e ridicat: sprijin pe palme și vârfuri | 30% din episoade pornesc în picioare; coboară fără să cadă pe spate |

<div align="center">
<img src="results/crawl_v2_postura.jpg" width="60%" alt="Postura Crawl v2">

*Crawl v2: postura „mers de urs”, cu bazinul sus și sprijin pe palme și pe vârfurile picioarelor.*
</div>

---

## Testele misiunii complete

Fiecare test al misiunii a scos la iveală o problemă, iar fiecare problemă a primit o corectură
documentată. Testele se fac cu politicile reale, în scena completă.

| Test | Ce s-a întâmplat | Cauza | Corectura |
|---|---|---|---|
| **M1** | stă ghemuit ~30 s sub placă, apoi cade pe spate la trecerea în târâre | MultiMode antrenat pe alt robot (300 N·m); Crawl nu pornise niciodată din picioare | MultiMode v2 (cupluri reale), Crawl v3 (pornire din picioare), pauză la târâre |
| **M2** | sub placa de 1.15 m înaintează în genunchi, cu brațele ridicate | e mai ușor pentru motoarele reale decât ghemuitul adânc | MultiMode v3 (genunchii pe sol penalizați) |
| **M3** | comută greșit între târâre și ridicare la intrare | scanerul de tavan e prins de trunchi, iar în patru labe nu mai privește în sus | spațiul liber calculat din geometria scenei |
| **M4** | rămâne șezând după trecerea în târâre | poziție nevăzută la antrenament | detectarea răsturnării + ridicare după spațiu |
| **M5** | se împiedică de o piatră când intră în târâre din mers | Crawl antrenat doar pe podea plată, de pe loc | oprire înainte de târâre + Crawl v4 (moloz, pornire din mers) |
| **M6** | ajunge la victimă, dar în patru labe ține capul aproape de sol și se ridică brusc | recompensa cerea doar talia sus; ridicarea era prea rapidă | Crawl v5, StandUp v3 |
| **M7** | cade pe spate la coborârea în patru labe | începe coborârea încă în mers | așteaptă oprirea + Crawl v6 |
| **M8** | coboară bine, apoi rămâne nemișcat | recompensele plăteau statul pe loc | coborâre și mers în patru labe calculate |
| **M9** | cade lângă placa de 0.75 m | probabil pornea cu un picior mai în față | așteaptă tălpile paralele, coborâre reoptimizată |
| **M10** | trece pe sub placă în patru labe, dar se ridică ciudat | StandUp e antrenat pentru căderi, nu pentru patru labe | ridicare calculată |
| **M11** | pare să meargă, inclusiv ridicarea | – | de confirmat cu o rulare înregistrată |

| M1: intrarea în bloc | M3: trecerea în patru labe la intrare | M4: căderea analizată |
|:---:|:---:|:---:|
| <img src="results/media/misiune_m1_intrare.gif" width="270"> | <img src="results/media/misiune_m3_patru_labe.gif" width="270"> | <img src="results/misiune_test4_rasturnat.jpg" width="270"> |

Scriptul misiunii scrie în consolă un rând pe secundă și un jurnal CSV, din care s-au analizat căderile:

```
[TRACE]   t= 10.12 MERS     x=  5.33 h=0.75 vertical=1.00 piept_jos= 0.02 liber=1.41 v=0.56 cmd=(0.35, 0.05)
[TRACE] t= 10.22 s  MERS -> TARARE  (spațiu liber 1.15 m)
[TRACE]   t= 11.14 TARARE   x=  6.07 h=0.19 vertical=0.53 piept_jos=-0.91 liber=1.15 v=1.25 cmd=(0.10, 0.00)
[TRACE] t= 13.70 s  TARARE -> RIDICARE  (răsturnat (piept_jos=-0.78), mă ridic și reiau)
```

*Fragment din testul M5: robotul intră în târâre cu 0.56 m/s, se împiedică și în 1 s e pe spate
(`piept_jos = -0.91`). Detectarea răsturnării pornește ridicarea.*

---

## Partea offline: mecatronică, percepție, navigație

Modulele din `sar/` sunt Python pur, cu teste unitare, și rulează fără Isaac. Demo-ul offline face misiunea
completă într-o lume 2.5D: explorare, detecție, confirmare, întoarcere și pauze termice.

<div align="center">
<img src="results/demo_mission.png" width="85%" alt="Demo offline: misiunea completă">
</div>

| Modul | Ce face |
|---|---|
| `mechatronics/motor_thermal.py` | model electro-termic al motoarelor (2 noduri: bobinaj și carcasă) și reducerea cuplului la supraîncălzire |
| `mechatronics/battery.py` | bilanț energetic și starea de încărcare a bateriei |
| `perception/thermal_camera.py` | cameră termică simulată din segmentare și adâncime, cu detector clasic |
| `perception/acoustic.py` | GCC-PHAT, direcția sursei sonore (DOA), triangulare |
| `navigation/elevation_map.py` | hartă 2.5D cu sol și tavan |
| `navigation/traversability.py` | ce mod de deplasare cere fiecare celulă |
| `navigation/planner.py` | A* pe (celulă, mod) și urmărirea traseului (pure pursuit) |
| `mission/state_machine.py` | managerul de misiune: explorare, investigare, confirmare, întoarcere, siguranță |

| Componentă | În demo-ul offline | În Isaac Sim |
|---|---|---|
| Hartă, traversabilitate, A*, misiune | modulele reale | aceleași module |
| Localizare acustică | modulul real (semnale simulate) | același modul, poziții din Isaac |
| Model termic, baterie | modulele reale | aceleași, cu cuplurile reale din fizică |
| Mișcarea robotului | cinematică (punct pe hartă) | politica RL pe G1 |
| Detecție termică | geometrică (distanță, câmp vizual) | cameră termică simulată + YOLO |

---

## Hardware și software

| | |
|---|---|
| **GPU** | NVIDIA GeForce RTX 5080 (laptop) |
| **Simulator** | NVIDIA Isaac Sim 6.2, PhysX 5 (GPU), randare RTX |
| **Cadru RL** | NVIDIA Isaac Lab 3.0, RSL-RL (PPO) |
| **Robot** | Unitree G1, 37 de articulații, limite de cuplu reale (88–139 N·m la picioare, 25 N·m la brațe) |
| **Sistem** | Windows 11, Python, PyTorch (CUDA) |
| **Viteză** | 37 000 – 79 000 de pași de simulare pe secundă, în funcție de scenă |

Instalarea Isaac Lab pe Windows e descrisă pas cu pas în [INSTALARE.md](INSTALARE.md).

---

## Structura proiectului

```
sar/                        # modulele sistemului (Python pur, testate, fără Isaac)
  config.py                 # parametrii robotului și ai modurilor de locomoție
  mechatronics/             # model termic al motoarelor, baterie
  perception/               # cameră termică simulată, localizare acustică
  navigation/               # hartă 2.5D, traversabilitate, A* multi-mod
  mission/                  # managerul de misiune
scripts/
  demo_offline.py           # misiunea completă într-o lume 2.5D (fără Isaac)
  grafice_antrenamente.py   # graficele din README, din valorile din docs/antrenamente.md
tests/                      # teste unitare (pytest)
isaac/                      # pachetul Isaac Lab trace_isaac, vezi isaac/README.md
  trace_isaac/robots.py     # G1 cu limitele reale de cuplu
  trace_isaac/quad_gait.py  # patru labe: coborâre, mers și ridicare calculate
  trace_isaac/tasks/
    multimode/              # TRACE-G1-MultiMode: mers + ghemuit, teren cu tavane joase
    standup/                # TRACE-G1-StandUp: ridicare după cădere
    crawl/                  # TRACE-G1-Crawl: patru labe, teren cu moloz
    mission/                # TRACE-G1-Mission: cartierul, blocul prăbușit, camera
  scripts/trace_mission.py  # misiunea în Isaac: automatul de stări cu cele 4 moduri
  scripts/check_task.py     # verificarea unui task (afișează eroarea completă)
docs/antrenamente.md        # jurnalul antrenamentelor și al testelor de misiune
results/                    # grafice, imagini și animații din simulare
```

---

## Rulare

### Partea offline (fără Isaac)

```bat
pip install numpy matplotlib pytest
python -m pytest -q
python scripts\demo_offline.py
```

Opțiuni: `--seed 3` (altă clădire), `--soc 0.15` (baterie puțină: testează întoarcerea),
`--ambient 45` (mediu fierbinte: testează pauza termică).

### Misiunea în Isaac Sim

```bat
cd C:\dev\IsaacLab
uv pip install -e C:\dev\trace-humanoid\isaac
uv run --extra isaacsim python C:\dev\trace-humanoid\isaac\scripts\trace_mission.py --viz kit physics=isaacsim_physx
```

### Antrenamente

```bat
uv run --extra isaacsim isaaclab train --rl_library rsl_rl --task TRACE-G1-Crawl physics=isaacsim_physx
uv run --extra isaacsim isaaclab play --rl_library rsl_rl --task TRACE-G1-Crawl --checkpoint latest --num_envs 16 --viz kit physics=isaacsim_physx
```

Toate task-urile și opțiunile sunt descrise în [isaac/README.md](isaac/README.md).

---

## Stadiu și plan

### Gata ✅

- modulele offline (mecatronică, percepție, navigație, misiune), cu teste și demo;
- politicile MultiMode v3, StandUp v3 și Crawl v7, toate pe G1 cu cupluri reale;
- coborârea, mersul și ridicarea din patru labe, pe traiectorii calculate;
- cartierul din București și blocul prăbușit;
- căutarea victimelor cu cameră termică și microfoane simulate (testată fără Isaac, cu un robot cinematic);
- misiunea în Isaac, cu cele 4 moduri, ridicarea după spațiu, camera și jurnalul de diagnostic.

### În lucru 🔧

- **testul complet al misiunii în Isaac**, de la stradă până la raportul cu cele două victime, fără căderi.

### Urmează 📋

1. misiunea cap-coadă, înregistrată (clip + jurnal CSV);
2. modelul termic al motoarelor și bateria, alimentate cu cuplurile reale din Isaac;
3. camera termică din imaginile Isaac (Replicator), date sintetice și un detector YOLO termic/RGB;
4. rețeaua de traversabilitate și planificarea pe tot traseul, nu doar în camere;
5. localizare din senzori (SLAM) în locul poziției din simulare;
6. sim-to-sim: politicile exportate (ONNX) rulate în alt simulator fizic;
7. experimente, clipul final și raportul.

| Săpt. | Livrabil | Stare |
|---|---|---|
| 1 (1–7 dec) | Instalare, G1 merge pe teren plat/accidentat, proiect propriu Isaac Lab | ✅ gata |
| 2 (8–14 dec) | Politica multi-mod; politicile de târâre și ridicare; harta și misiunea în Isaac | 🔧 aproape gata |
| 3 (15–21 dec) | Model de actuator, termic și baterie în Isaac | 📋 urmează |
| 4 (22–28 dec) | Date sintetice (Replicator), camera termică în Isaac | 📋 urmează |
| 5 (29 dec–4 ian) | YOLO termic/RGB, rețeaua de traversabilitate, planificatorul în misiune | 📋 urmează |
| 6 (5–10 ian) | Sim-to-sim (PhysX ↔ Newton/MuJoCo-Warp), experimente, video, raport | 📋 urmează |

---

<div align="center">

*Construit cu NVIDIA Isaac Sim și Isaac Lab. NVIDIA, Isaac Sim, Isaac Lab și PhysX sunt mărci ale NVIDIA
Corporation. Unitree și G1 sunt mărci ale Unitree Robotics. Proiect academic, fără legătură oficială cu
aceste companii.*

</div>

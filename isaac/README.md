# Mediile Isaac Lab ale proiectului TRACE · Humanoid Search & Rescue on NVIDIA Isaac

Pachetul `trace_isaac` se instalează în mediul Isaac Lab (`C:\dev\IsaacLab\.venv`) și își înregistrează
singur task-urile, deci comenzile `isaaclab train / play / list_envs` le găsesc direct.

## Instalare (o singură dată, din cmd)

```bat
cd C:\dev\IsaacLab
uv pip install -e C:\dev\trace-humanoid\isaac
uv run --extra isaacsim isaaclab list_envs --keyword TRACE
```

Instalarea e „editabilă”: după `git pull` în `trace-humanoid` modificările se văd imediat, fără reinstalare.

## Task-uri

| Task | Ce învață |
|---|---|
| `TRACE-G1-MultiMode` | mers în picioare și ghemuit, după comanda de înălțime a bazinului și tavanul din față |
| `TRACE-G1-StandUp` | ridicare de jos după cădere (de pe burtă, de pe spate sau de pe o parte) |
| `TRACE-G1-Crawl` | deplasare în patru labe sub un plafon jos, pe moloz, după comanda de viteză |
| `TRACE-G1-Mission` | cartier din București cu un bloc prăbușit (fără antrenament): misiunea completă cu cele trei politici |

Versiunile curente: MultiMode v3, StandUp v3, Crawl v7 (doar pentru redresare; mersul în patru labe e calculat). Istoria antrenamentelor, cu configurații,
rezultate și imagini, e în `docs/antrenamente.md`. Antrenamentele noi pornesc de la versiunea anterioară
(`--checkpoint <folder>\model_XXXX.pt`). Atenție: ultimul model al unei ajustări fine de 1500 de iterații
pornite de la `model_N.pt` e `model_{N+1499}.pt` (de exemplu 2999 → 4498).

### TRACE-G1-MultiMode

Pornește de la `Isaac-Velocity-Rough-G1` și adaugă:

- **teren cu tavan jos** (`terrains.py`): o placă prăbușită în formă de inel deasupra unei podele cu moloz.
  Robotul pornește sub cer liber și trebuie să treacă pe sub placă. Curriculumul coboară placa
  de la 1.60 m la 1.05 m. 40% din dale sunt cu tavan, restul sunt terenul accidentat standard;
- **scaner de tavan**: raze în sus din trunchi, pe o grilă de 1.5 × 1.0 m în fața robotului;
- **comanda `base_height`** (înălțimea bazinului față de sol), limitată după tavanul văzut, la fel ca
  în planificatorul TRACE (1.00 m liber → 0.52 m, 1.45 m liber → 0.74 m);
- **recompensa `track_base_height_exp`**. Atingerea tavanului cu trunchiul/capul încheie episodul.

```bat
:: verificare rapidă a scenei (fără politică)
uv run --extra isaacsim isaaclab zero_agent --task TRACE-G1-MultiMode --num_envs 16 --viz kit physics=isaacsim_physx

:: antrenament (~3000 iterații)
uv run --extra isaacsim isaaclab train --rl_library rsl_rl --task TRACE-G1-MultiMode physics=isaacsim_physx

:: vizualizare
uv run --extra isaacsim isaaclab play --rl_library rsl_rl --task TRACE-G1-MultiMode --checkpoint latest --num_envs 16 --viz kit physics=isaacsim_physx
```

În TensorBoard urmărește în plus `Episode_Reward/track_base_height_exp`, `Metrics/base_height/error_height`
și `Curriculum/terrain_levels`.

### TRACE-G1-StandUp

Teren plat, robot G1 complet. Robotul pornește căzut în poziții aleatoare și e recompensat pentru
înălțimea bazinului, pentru poziția verticală a bazinului și a trunchiului, pentru timpul petrecut în picioare
și pentru nemișcare după ridicare. Contactul cu solul nu mai încheie episodul.

```bat
uv run --extra isaacsim isaaclab zero_agent --task TRACE-G1-StandUp --num_envs 16 --viz kit physics=isaacsim_physx
uv run --extra isaacsim isaaclab train --rl_library rsl_rl --task TRACE-G1-StandUp physics=isaacsim_physx
uv run --extra isaacsim isaaclab play --rl_library rsl_rl --task TRACE-G1-StandUp --checkpoint latest --num_envs 16 --viz kit physics=isaacsim_physx
```

Metrici de urmărit: `Episode_Reward/standing_bonus` (de la 0 spre ~2 × fracțiunea de timp în picioare)
și `Episode_Reward/height_progress`. Dacă apare o eroare de memorie PhysX, adaugă `--num_envs 2048`.


### TRACE-G1-Crawl

Robot G1 complet, cu limitele reale de cuplu. Robotul se deplasează **în patru labe** („mers de urs”, pe palme
și pe vârfurile picioarelor) după comanda de viteză (0–0.4 m/s înainte, rotire ±0.5 rad/s), fără să treacă
de un **plafon virtual la 0.65 m** (verificat pe bazin, trunchi și creștetul capului). Direcția „înainte” e
direcția capului (axa trunchiului proiectată pe orizontală), nu axa x a bazinului.

- **Pornire:** 30% din episoade pornesc în picioare, cu viteză înainte de 0–0.6 m/s, ca un robot care vine din
  mers. Restul pornesc căzute (85% pe burtă, 15% pe spate).
- **Teren (v4):** 75% din dale au moloz mărunt ca în misiune (`crawl/terrain.py`: 10–70 de bucăți de 3–10 cm
  pe dala de 8 × 8 m), restul sunt plate.
- **Recompense:** urmărirea vitezei, pieptul spre sol, trunchiul ridicat (0.15 → 0.35 m). Penalizări pentru
  plafon, pentru contactul burții cu solul și pentru picioarele ridicate.

```bat
uv run --extra isaacsim isaaclab zero_agent --task TRACE-G1-Crawl --num_envs 16 --viz kit physics=isaacsim_physx
uv run --extra isaacsim isaaclab train --rl_library rsl_rl --task TRACE-G1-Crawl physics=isaacsim_physx
uv run --extra isaacsim isaaclab play --rl_library rsl_rl --task TRACE-G1-Crawl --checkpoint latest --num_envs 16 --viz kit physics=isaacsim_physx
```

Metrici de urmărit: `Episode_Reward/crawl_lin_vel` (max 1.5), `torso_lift` (max 1), `chest_down` (max 0.5),
`track_ang_vel_z_exp` (max 1), iar `ceiling`, `belly_contact` și `feet_high` spre 0.

### Verificarea unui task

Dacă `isaaclab train` se oprește fără niciun mesaj, scriptul de verificare creează mediul cu 16 roboți,
rulează 50 de pași și afișează eroarea completă:

```bat
cd C:\dev\IsaacLab
uv run --extra isaacsim python C:\dev\trace-humanoid\isaac\scripts\check_task.py --task TRACE-G1-Crawl physics=isaacsim_physx
```

Scriptul trebuie rulat din `C:\dev\IsaacLab`. Din alt folder apare eroarea `No module named 'isaaclab'`.

## Misiunea în blocul prăbușit (`TRACE-G1-Mission`)

**Harta**: un cartier în stil bucureștean (`trace_isaac/tasks/mission/city.py`). Conține:

- blocuri P+4 și P+10 cu balcoane (multe închise cu geam), aparate de aer condiționat, intrări de scară, camere ale liftului pe acoperiș;
- un bloc-turn, un bulevard cu 2 × 2 benzi, o stradă laterală, mașini parcate, copaci și stâlpi;
- la intervenție, o autospecială de pompieri și o ambulanță.

Cartierul e doar decor, fără coliziuni.

**Zona de intervenție** (`site.py`): un bloc P+4 al cărui tronson s-a prăbușit „în clătite”. Tronsonul vecin a rămas în picioare, cu plăcile rupte. Robotul pornește din curtea blocului (x = −17 m) și urmează traseul:

| x față de start | Zonă | Spațiu liber | Mod |
|---|---|---|---|
| 0 – 5.5 m | curtea blocului, moloz | cer liber | 1. mers |
| 5.5 – 7 m | intrarea (placa se vede în față) | 1.15 m | 2. ghemuit |
| 7 – 11.5 m | gol sub placa etajului 1 | 1.15 m | 2. ghemuit |
| ~11 m | înainte de golul jos | 0.75 m în față | oprire 1 s, apoi 3. patru labe |
| 11.5 – 12.5 m | fisură | ~2.8 m (dar golul jos e în față) | 3. patru labe |
| 12.5 – 16.5 m | gol foarte strâmt | 0.75 m | 3. patru labe |
| 16.5 – 24.5 m | camera rămasă întreagă la parter | 2.3 m | 4. ridicare, apoi 1. mers |

Victima e la 21.5 m de start, în cameră.

**Aspectul realist** (`visuals.py`, `people.py`) e doar vizual: plăci rupte cu armătură, ziduri sparte, moloz, mobilă
răsturnată, victima cu picioarele sub o placă, doi salvatori. Robotul și senzorii folosesc în continuare piesele simple
din `site.py`, neschimbate. Modelele și texturile sunt ale NVIDIA și se descarcă de pe serverul lor la prima rulare (nu
sunt în repo). `--decor simplu` revine la piesele colorate.

**Interfața web, harta și vocea.** Șapte pagini: situația misiunii, hartă 3D, jurnalul operațiunii (se descarcă și ca CSV), starea robotului, senzori, imagini, victime și raport. Merg fără internet; doar
recunoașterea vocală are nevoie de el. La pornire se deschide în browser `http://127.0.0.1:8765/`, doar pe acest calculator: clădirea desenată din
punctele scanate de dronă și de robot, victimele, pericolele, jurnalul și comenzile. Microfonul e oprit până apeși butonul sau tasta
`M` și se oprește la fel. Vocea merge în Chrome sau Edge și cere internet: browserul trimite sunetul la serviciul lui de recunoaștere.
Exemple: „oprește-te”, „continuă”, „câte victime ai găsit?”, „e periculos?”, „unde ești?”, „arată salvatorul”. Toate există și ca butoane.

Opțiuni: `--fara_bord` (fără modelele de tălpi, motoare, baterie, localizare și vibrații), `--fara_web`, `--fara_drona`, `--fara_replica`.

**Obstacole pe jos.** Pe traseu sunt trei obstacole libere (două cărămizi și o bucată de beton): au masă și frecare și se mișcă dacă sunt lovite. Robotul
le vede cu camera de adâncime, le măsoară și le ocolește (chenar portocaliu în „Camera robotului”). La final, consola spune câte a
mutat. Pentru comparație, `--fara_obstacole` oprește ocolirea.

După raport, salvatorii intră, le pun victimelor mască de oxigen și folie termică, iar misiunea se încheie.

Replica mișcă și podeaua: `--cutremur 2` dublează forța, `--cutremur 0` lasă doar imaginea zguduită; `--fara_praf` oprește praful.
`--localizare proprie`: robotul merge după poziția calculată de el (IMU, encodere, pereții scanați), nu după cea din simulare.
Dacă placa video nu ține pasul, detaliile scad singure; `--calitate maxima` oprește asta.

Robotul merge implicit în ritm rapid (~3 min cu tot cu salvatorii); `--ritm sigur` readuce vitezele dinainte.

Pentru teste rapide există și scena simplă `TRACE-G1-Mission-Corridor` (`building.py`), cu opțiunea `--scene coridor`.

### Căutarea victimelor (`search.py`)

Robotul știe doar unde e intrarea. Ajuns în camere, face singur restul:

1. **ascultă** 1.5 s: `sar/perception/acoustic.py` dă direcția bătăilor (4 microfoane, GCC-PHAT);
2. **privește** de 2 ori pe secundă: raze trase prin geometria blocului dau adâncimea, iar `sar/perception/thermal_camera.py`
   imaginea termică (96×64, praf, zgomot). Zidurile ascund ce e în spatele lor;
3. **își face harta** (celule de 10 cm) și merge spre sursele calde neverificate, apoi spre marginea zonei văzute;
4. **decide** de la cel mult ~2.3 m: 28–38 °C = om, altfel sursă falsă. Dacă bătăile vin din direcția lui, „răspunde”;
5. **ajută victima**: o întreabă dacă aude, numără bătăile, îi măsoară respirația și îi dă o prioritate (galben sau roșu);
   celei conștiente îi lasă pachetul de pe spate, celeilalte o lumină care clipește;
6. **trimite raportul** în PDF, în `D:\rapoartetrace` (alt dosar: `--rapoarte CALE`; dacă discul lipsește, în `logs\trace_mission`).
   Îl tipărește Edge, în fundal. Pagina HTML și datele `.json` rămân în `logs\trace_mission`: victimele în ordinea
   evacuării, drumul și riscul clădirii pe zone, cu măsuri pentru salvatori;
7. **salvatorii intră**: montează popi sub plăci și merg pe drumul trimis, întâi la victima cu prioritate roșie.

În „Camera robotului”, un chenar galben încadrează sursa caldă: „CALD: VERIFIC”, apoi „VICTIMA 1” sau „RESPINS”, ca în raport.

Sub imaginea termică, fereastra „Pericole pentru om” are trei bare: gaz metan, monoxid de carbon și radiații. Se umplu după camera
în care e robotul și devin galbene la pragul de atenție și roșii la cel de pericol; robotul anunță cu voce. Valorile sunt simulate.

Robotul poartă o vestă și o cască în culorile IGSU (costum de proiect, fără emblema oficială). Vocea și sunetele se redau pe
Windows, doar în timp real; sursele lor sunt în `trace_isaac\assets\sunete\SURSE.md`. Opțiuni: `--fara_sunet`,
`--fara_salvatori`. Salvatorii apar doar cu decorul realist.

**Voci mai naturale.** Scriptul de mai jos generează toate replicile cu vocile neurale Emil (robotul, salvatorul) și Alina (victima).
Se rulează o singură dată, cu internet; trimite la Microsoft doar textele replicilor. Cu `--robot alina`, robotul are voce de femeie.
Ca să revii la vocile vechi, șterge `isaac\trace_isaac\assets\sunete\naturale`.

```bash
uv run --no-project --with edge-tts --with soundfile --with numpy python C:\dev\trace-humanoid\isaac\scripts\voci_naturale.py
```

Răspunsul victimei, respirația și distanțele sunt simulate; evaluarea riscului e orientativă și nu înlocuiește un expert.

Limite: poziția robotului vine din simulare (nu există SLAM), camera termică vede geometria simplă a scenei, nu decorul, iar
fiecare om e aproximat cu câteva cutii la temperatura pielii și a hainelor.

**Camera robotului** apare în dreapta ferestrei, cu imaginea termică sub ea. E stabilizată: privește înainte și când robotul e în
patru labe. `--fara_pov` le oprește (scena nu mai e desenată de două ori).

**Scriptul** `scripts/trace_mission.py` încarcă cele trei politici exportate și le comută după un automat de stări.
Pentru fiecare politică ia singur cel mai nou antrenament complet (cel puțin 1000 de iterații) care are
`exported/policy.pt`, adică pentru care s-a rulat `play`. Căile alese apar în consolă la pornire și se pot
impune cu `--multimode`, `--standup` și `--crawl`.

Spațiul liber se calculează din geometria scenei: cea mai joasă placă deasupra robotului și până la 1.6 m în
față. Nu se folosește scanerul de pe trunchi, care în patru labe nu mai privește în sus. Stările:

- **MERS** cu MultiMode, când spațiul liber e ≥ 1.45 m;
- **GHEMUIT** cu MultiMode, când spațiul liber e între 1.0 și 1.45 m (bazinul coboară automat după tavan);
- **PATRU_LABE** când spațiul liber e < 1.0 m (`--quad_below`): se oprește, coboară printr-o secvență fixă și merge cu un ciclu
  calculat (`trace_isaac/quad_gait.py`). Dacă se răstoarnă, politica Crawl îl redresează. `--quad politica` folosește doar Crawl;
- **RIDICARE** după 2 s de spațiu liber > 1.6 m, pe o traiectorie calculată din patru labe; cu StandUp după o cădere acolo unde are loc să stea în picioare. Dacă a căzut sub o placă, se ridică în patru labe (Crawl);
- **GĂSIT**: oprire la 1.3 m de victimă.

```bat
cd C:\dev\IsaacLab
uv run --extra isaacsim python C:\dev\trace-humanoid\isaac\scripts\trace_mission.py --viz kit physics=isaacsim_physx
:: cu cameră liberă, de sus, peste tot cartierul:
uv run --extra isaacsim python C:\dev\trace-humanoid\isaac\scripts\trace_mission.py --free_camera --viz kit physics=isaacsim_physx
:: scena simplă de test:
uv run --extra isaacsim python C:\dev\trace-humanoid\isaac\scripts\trace_mission.py --scene coridor --viz kit physics=isaacsim_physx
```

În consolă apar tranzițiile (`[TRACE] t=... GHEMUIT -> PATRU_LABE ...`). Pe lângă ele apare un rând pe
secundă cu starea, poziția, înălțimea bazinului, cât de vertical e robotul, cât de mult privește pieptul spre
sol, spațiul liber, viteza reală și comanda. Aceleași coloane se scriu la final în
`logs\trace_mission\<data_ora>.csv`.

**Camera** (taste în fereastra Isaac):

| Tastă | Efect |
|---|---|
| `C` | urmărire pornită / oprită; oprită = cameră liberă, controlată cu mouse-ul |
| `1` | urmărire din spate; camera coboară singură sub plăci, odată cu robotul |
| `2` | urmărire laterală, cu blocul în secțiune (fără peretele dinspre cameră și fără plăcile de deasupra) |
| `3` | urmărire de sus, cu blocul în secțiune |
| `V` | blocul întreg / în secțiune |
| `4` | după raport, urmărește primul salvator |
| `5` | urmărește drona |
| `R` | replică seismică, oriunde ar fi robotul (în camera 2 vine și singură) |
| `P` | împinge robotul, ca să se vadă cum se ridică |
| `L` | lanterna de pe casca robotului pornită / oprită |
| `I` | lumina din interior pornită / oprită |
| `+` / `-` | mai multă / mai puțină lumină în interior (la pornire: `--lumina 2`) |

Secțiunea e doar vizuală: fizica și scanerele robotului folosesc în continuare blocul întreg.

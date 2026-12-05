# Mediile Isaac Lab ale proiectului TRACE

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
| `TRACE-G1-Crawl` | târâre pe burtă / în patru labe sub un plafon jos, după comanda de viteză |
| `TRACE-G1-Mission` | cartier din București cu un bloc prăbușit (fără antrenament): misiunea completă cu cele trei politici |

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

Teren plat, robot G1 complet cu limitele reale de cuplu. Robotul pornește căzut pe burtă și trebuie să
se deplaseze după comanda de viteză (0–0.4 m/s înainte, rotire ±0.5 rad/s) fără să treacă de un
**plafon virtual la 0.65 m** (verificat pe bazin, trunchi și creștetul capului). Direcția „înainte” e
direcția capului (axa trunchiului proiectată pe orizontală), nu axa x a bazinului.

```bat
uv run --extra isaacsim isaaclab zero_agent --task TRACE-G1-Crawl --num_envs 16 --viz kit physics=isaacsim_physx
uv run --extra isaacsim isaaclab train --rl_library rsl_rl --task TRACE-G1-Crawl physics=isaacsim_physx
uv run --extra isaacsim isaaclab play --rl_library rsl_rl --task TRACE-G1-Crawl --checkpoint latest --num_envs 16 --viz kit physics=isaacsim_physx
```

Metrici de urmărit: `Episode_Reward/crawl_lin_vel` (max 1.5), `Episode_Reward/ceiling` (spre 0),
`Episode_Reward/chest_down` (max 0.5) și `Episode_Reward/track_ang_vel_z_exp` (max 1).
În v2 (corpul ridicat, în patru labe) se adaugă `Episode_Reward/torso_lift` (max 1), `belly_contact` și `feet_high` (spre 0).


## Misiunea în blocul prăbușit (`TRACE-G1-Mission`)

**Harta**: un cartier în stil bucureștean (`trace_isaac/tasks/mission/city.py`). Conține:

- blocuri P+4 și P+10 cu balcoane (multe închise cu geam), aparate de aer condiționat, intrări de scară, camere ale liftului pe acoperiș;
- un bloc-turn, un bulevard cu 2 × 2 benzi, o stradă laterală, mașini parcate, copaci și stâlpi;
- la intervenție, o autospecială de pompieri și o ambulanță.

Cartierul e doar decor, fără coliziuni.

**Zona de intervenție** (`site.py`): un bloc P+4 al cărui tronson s-a prăbușit „în clătite”. Tronsonul vecin a rămas în picioare, cu plăcile rupte. Robotul pornește din curtea blocului (x = −17 m) și urmează traseul:

| x față de start | Zonă | Spațiu liber | Mod așteptat |
|---|---|---|---|
| 0 – 7 m | curtea blocului, moloz | cer liber | mers |
| 7 – 11.5 m | gol sub placa etajului 1 | 1.15 m | ghemuit |
| 11.5 – 12.5 m | fisură | ~2.8 m | mers ghemuit |
| 12.5 – 16.5 m | gol foarte strâmt | 0.75 m | târâre |
| 16.5 – 24.5 m | camera rămasă întreagă la parter | 2.3 m | ridicare, apoi mers |

Victima e la 21.5 m de start, în cameră.

Pentru teste rapide există și scena simplă `TRACE-G1-Mission-Corridor` (`building.py`), cu opțiunea `--scene coridor`.

**Scriptul** `scripts/trace_mission.py` încarcă cele trei politici exportate (`exported/policy.pt` din folderele din
`docs/antrenamente.md`) și le comută după un automat de stări:

- **MERS** cu MultiMode, când spațiul liber e ≥ 1.45 m;
- **GHEMUIT** cu MultiMode, când spațiul liber e între 1.0 și 1.45 m (bazinul coboară automat după tavan);
- **PATRU_LABE** cu Crawl, când spațiul liber e < 1.0 m (`--quad_below`): se oprește 1 s, apoi se lasă în patru labe;
- **RIDICARE** cu StandUp, după 2 s de spațiu liber > 1.6 m sau după o cădere acolo unde are loc să stea în picioare. Dacă a căzut sub o placă, se ridică în patru labe (Crawl);
- **GĂSIT**: oprire la 1.3 m de victimă.

```bat
cd C:\dev\IsaacLab
uv run --extra isaacsim python C:\dev\trace-humanoid\isaac\scripts\trace_mission.py --viz kit physics=isaacsim_physx
:: cu cameră liberă, de sus, peste tot cartierul:
uv run --extra isaacsim python C:\dev\trace-humanoid\isaac\scripts\trace_mission.py --free_camera --viz kit physics=isaacsim_physx
:: scena simplă de test:
uv run --extra isaacsim python C:\dev\trace-humanoid\isaac\scripts\trace_mission.py --scene coridor --viz kit physics=isaacsim_physx
```

În consolă apar tranzițiile (`[TRACE] t=... MERS -> TARARE ...`). La final se scrie traseul în `logs\trace_mission\<data_ora>.csv`.

**Camera** (taste în fereastra Isaac):

| Tastă | Efect |
|---|---|
| `C` | urmărire pornită / oprită; oprită = cameră liberă, controlată cu mouse-ul |
| `1` | urmărire din spate; camera coboară singură sub plăci, odată cu robotul |
| `2` | urmărire laterală, cu blocul în secțiune (fără peretele dinspre cameră și fără plăcile de deasupra) |
| `3` | urmărire de sus, cu blocul în secțiune |
| `V` | blocul întreg / în secțiune |
| `L` | lanterna robotului pornită / oprită |

Secțiunea e doar vizuală: fizica și scanerele robotului folosesc în continuare blocul întreg.

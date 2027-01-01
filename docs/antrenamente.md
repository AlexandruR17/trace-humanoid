# Jurnal de antrenamente RL (Isaac Lab)

Toate antrenamentele rulează pe laptop: RTX 5080 Laptop GPU (16 GB), Windows 11, Isaac Lab 3.0, PhysX,
4096 de medii paralele, PPO din RSL-RL.

---

## A0. Referință: G1 Rough (mediul standard Isaac Lab)

- **Scop:** să verificăm instalarea și să obținem un mers de bază pentru comparație.
- **Rezultat:** antrenamentul a decurs normal. În `play`, robotul merge stabil pe teren accidentat.

---

## A1. TRACE-G1-MultiMode v1 (mers + ghemuire sub tavane joase)

| Parametru | Valoare |
|---|---|
| Mediu | `TRACE-G1-MultiMode` (`isaac/trace_isaac/tasks/multimode`) |
| Data | 2026-12-02 |
| Iterații | 3000 (24 de pași × 4096 de medii = 98 304 pași per iterație) |
| Pași de simulare în total | 294 912 000 (~295 M) |
| Durată | 4517.8 s (1 h 15 min), ~1.42 s per iterație, ~69 500 de pași/s |
| Rețea | MLP [512, 256, 128], ELU (actor + critic) |
| Teren | teren accidentat Isaac Lab (60%) + plăci joase cu dărâmături (40%), curriculum pe niveluri |
| Plăci joase | spațiu liber de 1.60 → 1.05 m în funcție de dificultate, 25 de dărâmături de 3–10 cm |
| Senzori noi | scanner de tavan (grilă de 1.5 × 1.0 m, raze în sus, 0.4 m în fața torsului) |
| Comandă nouă | înălțimea bazei de 0.50–0.74 m, limitată automat de tavanul văzut în față |
| Recompensă nouă | `track_base_height_exp`, ponderea 1.0, σ = 0.05 m |
| Viteză comandată | v_x de 0–0.8 m/s, plus v_y și ω_z din configurația G1 |

### Evoluție

| Iterație | Recompensă medie | Lungime episod | Eroare înălțime [m] | Nivel teren | Căderi (base_contact) |
|---:|---:|---:|---:|---:|---:|
| 58 | −4.38 | 50 | 0.59 | – | ~1.00 |
| 301 | 4.19 | 911 | 0.12 | 1.03 | 0.22 |
| 712 | – | – | 0.108 | 2.54 | 0.14 |
| 1040 | 7.42 | 937 | 0.094 | 4.38 | 0.10 |
| ~2800 | ~20.5 | ~980 | ~0.06 | 5.77 | 0.022 |
| **2999** | **23.19** | **981** | **0.047** | **5.70** | **0.024** |

Valorile finale, mediate pe ultimele ~100 de iterații:

- eroarea de înălțime: ~0.045 m (între 0.033 și 0.07), la o înălțime comandată medie de ~0.65 m;
- recompensa de înălțime: ~0.61 din maximum 1.0;
- eroarea de viteză liniară: ~0.20 m/s;
- eroarea de viteză de rotație: ~0.64 rad/s;
- rata de succes (metrica comenzii de viteză): ~0.97–1.00;
- terminări: ~97.6% prin expirarea timpului, ~2.4% prin căderi;
- deviația standard a acțiunilor: 1.39, adică încă destul de multă explorare.

### Observații

- Robotul a învățat să-și coboare bazinul la comandă. Eroarea de înălțime a scăzut de la 0.59 m la ~0.045 m.
- Curriculumul se stabilizează la nivelul ~5.7, adică majoritatea roboților se află pe terenurile grele.
- Căderile sunt rare, ~2%.
- Eroarea de rotație (ω_z) rămâne relativ mare, ~0.64 rad/s.
- Deviația standard a acțiunilor nu a scăzut sub 1.39, ceea ce indică faptul că politica încă explorează. Un fine-tuning ar putea lua în calcul o entropie mai mică.

### Verificare vizuală (`play`)

Robotul merge ghemuit pe sub plăcile joase fără să le lovească. **Politica de mers și ghemuire e validată.**

### Comenzi folosite

```bash
uv run --extra isaacsim isaaclab train --rl_library rsl_rl --task TRACE-G1-MultiMode physics=isaacsim_physx
uv run --extra isaacsim isaaclab play --rl_library rsl_rl --task TRACE-G1-MultiMode --checkpoint latest --num_envs 16 --viz kit physics=isaacsim_physx
```

Checkpoint-urile sunt în `C:\dev\IsaacLab\logs\rsl_rl\trace_g1_multimode\<data_ora>\model_*.pt`. Nu sunt urcate pe GitHub.

---

## A2. TRACE-G1-StandUp (ridicare de jos)

- **Mediu:** `TRACE-G1-StandUp` (`isaac/trace_isaac/tasks/standup`), pe teren plat, cu robotul G1 complet (cu coliziuni pe brațe).
- **Start:** robotul e lăsat să cadă de la 0.35–0.50 m pe burtă, pe spate sau pe o parte. 10% din medii pornesc în picioare.
- **Recompense:**
  - înălțimea bazinului (0 culcat → 1 la 0.74 m), ponderea 2;
  - bazin vertical, ponderea 1;
  - trunchi vertical, ponderat cu înălțimea, ponderea 1;
  - bonus „în picioare” (h > 0.62 m și verticalitate > 0.95), ponderea 2;
  - penalizare pentru mișcare după ridicare, ponderea −0.5;
  - penalizările de netezime moștenite de la G1.
- **Terminări:** doar expirarea timpului (10 s). Contactul trunchiului cu solul e permis.
- **Durată:** 3000 de iterații, 4224 s (1 h 10 min), ~1.24 s per iterație, ~79 000 de pași/s.

### Evoluție

| Iterație | Recompensă medie | height_progress (max 2) | pelvis_upright (max 1) | standing_bonus (max 2) | Deviația std. a acțiunilor |
|---:|---:|---:|---:|---:|---:|
| 45 | −0.89 | 0.03 | 0.57 | 0.008 | 0.80 |
| **2999** | **48.47** | **1.95** | **0.96** | **1.91** | **0.86** |

Valorile `Episode_Reward/*` sunt ponderea × media pe durata episodului. `standing_bonus` = 1.91 / 2 înseamnă
că robotul stă în picioare ~95% din cele 10 s ale episodului. Asta include și căderea de la început.

### Observații

- Politica învață să se ridice din toate pozițiile de start și apoi stă pe loc (`standing_still` ≈ −0.18, mic).
- **Suspiciune:** 95% din timp în picioare înseamnă că robotul ajunge în picioare în ~0.5 s după ce e lăsat să cadă,
  ceea ce e nerealist de rapid. Cauza probabilă: actuatorii modelului G1 din Isaac Lab au limita de cuplu de 300 N·m
  și pentru brațe (G1 real: ~25 N·m la brațe, ~90–140 N·m la picioare). Politica poate „sări” în picioare
  folosind forțe imposibile pe robotul real. De verificat în `play`. Pentru transferul sim-to-sim și sim-to-real
  trebuie limite de cuplu realiste (versiunea v2).

### Verificare vizuală (`play`)

![Secvența de ridicare v1, cadre la 0.2 s](../results/standup_v1_secventa.jpg)

Cadrele sunt extrase din înregistrarea `play` la 0.2 s distanță:

- **0.5 s:** resetare, roboții cad;
- **0.6–1.4 s:** pe sol, se strâng ghem și se rostogolesc;
- **1.6–2.0 s:** se aruncă în sus cu brațele și picioarele desfăcute, unii fiind scurt în aer (umbra se desprinde de corp);
- **2.2 s:** toți sunt în picioare.

**Concluzie:** politica funcționează (100% se ridică), dar mișcarea e explozivă și nerealistă (~1.5 s de pe sol în picioare).
După ridicare, roboții stau cu brațele ridicate în poziții aleatoare și cu picioarele larg depărtate.

---

## A3. TRACE-G1-StandUp v2 (ridicare realistă)

Modificări față de v1:

- limite de cuplu ca la G1 real (`isaac/trace_isaac/robots.py`):

  | Articulații | v1 | v2 |
  |---|---|---|
  | Șold pitch/yaw, talie | 300 N·m | 88 N·m |
  | Șold roll, genunchi | 300 N·m | 139 N·m |
  | Umăr, cot | 300 N·m | 25 N·m |
  | Degete | 300 N·m | 5 N·m |

  În plus, limite de viteză de 20–37 rad/s;
- penalizare pentru viteza verticală a bazinului peste 0.8 m/s, ponderea −2, contra săriturilor;
- penalizare pentru viteza articulațiilor, ponderea −1e-4;
- după ridicare, penalizare pentru abaterea brațelor și a șoldurilor (roll/yaw) de la postura implicită, ponderea −0.3 fiecare.

Antrenamentul pornește de la checkpoint-ul v1 (fine-tuning): +1500 iterații (iterațiile 3000–4499),
2128.8 s (35 min), ~1.26 s per iterație.

### Valori finale (iterația ~4499) față de v1

| Metrică | v1 (it. 2999) | v2 (it. 4499) |
|---|---:|---:|
| Recompensă medie | 48.5 | 43.3 (are termeni de penalizare în plus) |
| height_progress (max 2) | 1.95 | 1.92 |
| pelvis_upright (max 1) | 0.96 | 0.95 |
| standing_bonus (max 2) | 1.91 | 1.86, adică ~93% din timp în picioare |
| vertical_overspeed | – | −0.016, aproape fără sărituri |
| arm_pose_standing | – | −0.50: abaterea totală a brațelor ~1.7 rad, ~0.14 rad per articulație |
| leg_pose_standing | – | −0.04 |
| Deviația std. a acțiunilor | 0.86 | 0.79 |

### Observații

- Cu cuplurile reale (25 N·m la brațe), robotul continuă să se ridice în aproape toate episoadele.
- Penalizarea pentru viteza verticală e mică, deci politica nu mai sare.
- Robotul încă stă în picioare ~93% din timp, deci ridicarea rămâne rapidă (sub ~1 s după contactul cu solul). De verificat în `play`.

### Verificare vizuală (`play`)

Cadre din clipul de `play` (pas de 0.2 s, după resetarea pe sol):

![StandUp v2: secvența de ridicare](../results/standup_v2_secventa.jpg)

- 0–0.2 s: robotul e întins pe sol.
- 0.2–0.8 s: trece în genunchi/șezut și se împinge cu mâinile.
- 1.0–1.2 s: se ridică printr-o genuflexiune.
- ~2 s: toți roboții sunt în picioare.
- Nu se mai vede faza de zbor din v1.

![StandUp v2: postura în picioare](../results/standup_v2_in_picioare.jpg)

- Brațele sunt mai jos decât în v1, dar mulți roboți încă țin un braț întins înainte sau lateral.
- Picioarele sunt depărtate, cu genunchii îndoiți, iar unii roboți sunt ușor aplecați.

### Comparație v1 → v2 („înainte și după”)

| Aspect | v1 (300 N·m) | v2 (cupluri reale) |
|---|---|---|
| Mod de ridicare | ghemuire, apoi săritură explozivă | genunchi, mâini, genuflexiune |
| Timp sol → în picioare | ~1.5 s, cu fază de zbor | ~2 s, fără zbor |
| Brațe în picioare | ridicate, poze ciudate | mai jos, dar adesea un braț întins |
| Picioare | foarte depărtate | depărtate, genunchi îndoiți |

Concluzie: v2 arată plauzibil fizic și e acceptată ca politică de ridicare. Postura brațelor poate fi rafinată ulterior (v3: greutate mai mare pe `arm_pose_standing`).

## A4. TRACE-G1-Crawl v1 (târâre sub plafon jos)

Configurare:

- teren plat, robot G1 complet cu cuplurile reale (ca la StandUp v2);
- pornire căzut pe burtă;
- comandă de viteză 0–0.4 m/s înainte și rotire ±0.5 rad/s, în „cadrul de târâre” (înainte = direcția capului);
- plafon virtual la 0.65 m, verificat pe bazin, trunchi și creștetul capului estimat;
- antrenare de la zero, 3000 de iterații.

| Termen | Greutate | Rol |
|---|---:|---|
| crawl_lin_vel | 1.5 | urmărirea vitezei în cadrul de târâre (std 0.25) |
| track_ang_vel_z_exp | 1.0 | urmărirea vitezei de rotire |
| ceiling | −4.0 | depășirea plafonului [m] |
| chest_down | 0.5 | pieptul orientat spre sol |
| joint_vel, action_rate, dof_acc | mici | netezime |

### Rezultate

3000 de iterații, 295M pași, 5080 s (1 h 25 min), ~63 000 pași/s.

| Metrică | it. 61 | it. 2999 | Max |
|---|---:|---:|---:|
| Recompensă medie | 11.9 | 40.9 | – |
| crawl_lin_vel | 0.59 | 1.44 | 1.5 |
| track_ang_vel_z_exp | 0.39 | 0.96 | 1.0 |
| ceiling | 0.000 | 0.000 | 0 |
| chest_down | 0.494 | 0.498 | 0.5 |
| action_rate_l2 | −0.46 | −0.10 | 0 |
| Deviația std. a acțiunilor | 0.78 | 0.36 | – |

### Observații

- Dacă robotul ar sta nemișcat, `crawl_lin_vel` ar fi ~0.85 și `track_ang_vel_z_exp` ~0.75 (o parte din comenzi sunt zero sau mici).
- Valorile finale, 0.96 și 0.96 din maxim, arată că urmărește foarte bine atât viteza înainte, cât și rotirea.
- Plafonul de 0.65 m nu e depășit niciodată, iar pieptul rămâne spre sol.
- Std-ul acțiunilor a scăzut la 0.36: politica e mult mai deterministă decât la StandUp.
- `Metrics/base_velocity/error_*` sunt calculate de Isaac Lab în cadrul bazinului, care pe burtă e rotit cu 90°, deci nu sunt relevante aici.
- Stilul de târâre (pe coate, în patru labe sau alunecare) trebuie verificat în `play`.

### Verificare vizuală (`play`)

![Crawl v1: un robot urmărit 6 s (pas 0.5 s)](../results/crawl_v1_secventa.jpg)

- Robotul **nu se târăște în patru labe**: stă întins pe burtă, cu brațele desfăcute, și **alunecă** împingându-se cu brațele.
- Un picior e ținut ridicat în aer, probabil ca balans sau pentru a reduce frecarea.
- Direcția și rotirea sunt urmărite corect, deci recompensele de viteză funcționează.
- Problema e stilul: trunchiul se freacă de sol, ceea ce pe moloz ar însemna uzură și blocări. Un G1 real nu se poate deplasa așa.
- Explicație: nicio recompensă nu cerea ca corpul să fie ridicat. Pe un sol plat cu frecare 0.8, alunecarea pe burtă e soluția cea mai simplă.

## A5. TRACE-G1-Crawl v2 (în patru labe)

Modificări față de v1 (restul rămâne la fel):

| Termen nou | Greutate | Rol |
|---|---:|---|
| belly_contact | −1.5 | numărul de contacte bazin/trunchi cu solul |
| torso_lift | 1.0 | înălțimea trunchiului: 0 la 0.15 m (pe sol) → 1 la 0.35 m (în patru labe) |
| feet_high | −2.0 | gleznele peste 0.30 m [m] |

Antrenare de la zero, 3000 de iterații. Nu am pornit din v1: politica v1 are std 0.36 (explorează puțin) și e blocată în alunecarea pe burtă.

### Rezultate

3000 de iterații, 295M pași, 6163.7 s (1 h 43 min), ~47 000–55 000 pași/s. E mai lent decât v1 din cauza contactelor în plus: mâini, genunchi, picioare.

| Metrică | it. 67 | it. 717 | it. 2999 | Max | v1 (it. 2999) |
|---|---:|---:|---:|---:|---:|
| Recompensă medie | 8.4 | 46.9 | 52.0 | – | 40.9 |
| crawl_lin_vel | 0.41 | 1.33 | 1.40 | 1.5 | 1.44 |
| track_ang_vel_z_exp | 0.19 | 0.81 | 0.94 | 1.0 | 0.96 |
| torso_lift | 0.52 | 0.99 | 1.00 | 1.0 | – |
| belly_contact | −0.014 | 0.000 | 0.000 | 0 | – |
| feet_high | −0.014 | −0.002 | −0.002 | 0 | – |
| ceiling | 0 | 0 | 0 | 0 | 0 |
| chest_down | 0.31 | 0.38 | 0.38 | 0.5 | 0.50 |
| action_rate_l2 | −0.54 | −0.26 | −0.14 | 0 | −0.10 |
| Deviația std. a acțiunilor | 0.87 | 0.58 | 0.42 | – | 0.36 |

### Observații

- Robotul a învățat să-și ridice trunchiul încă din primele ~100 de iterații. La ~700 de iterații se deplasa deja bine, iar restul antrenamentului a rafinat mișcarea.
- Trunchiul nu mai atinge solul, iar urmărirea vitezei e aproape la nivelul v1 (1.40 față de 1.44), deși mersul cu corpul ridicat e mai greu de coordonat.
- `chest_down` 0.38 înseamnă un trunchi înclinat cu ~40° față de orizontală (vezi mai jos: bazinul e mai sus decât capul).

### Verificare vizuală (`play`)

Atenție: primul `play` a încărcat din greșeală un antrenament pornit accidental și oprit după 4 minute (doar `model_0.pt`, folderul `2026-12-04_20-22-04`), deoarece `--checkpoint latest` ia ultimul folder. Am mutat folderul în `logs/rsl_rl/_nefolosite`, după care `play` a încărcat v2 (`2026-12-04_18-27-20/model_2999.pt`).

![Crawl v2: postura de deplasare](../results/crawl_v2_postura.jpg)

- Robotul se deplasează în **„mers de urs”** (bear crawl): sprijin pe palme și pe vârfurile picioarelor, cu bazinul sus (corpul în formă de V întors) și capul jos.
- Trunchiul nu mai atinge solul, iar gleznele stau pe sol.
- Bazinul rămâne sub plafonul de 0.65 m.
- Față de v1 (alunecare pe burtă), e un mers patruped real, potrivit pentru goluri de ~0.6–0.7 m. E și stilul de târâre folosit de oameni când nu trebuie să stea complet lipiți de sol.
- Ce se poate rafina: brațele sunt foarte depărtate lateral, iar pentru goluri mai joase (<0.5 m) ar trebui un mers în patru labe pe genunchi, cu un plafon mai jos (v3, opțional).

## M1. Primul test de misiune (cartierul din București, 4.12.2026)

Scenariu `TRACE-G1-Mission` (blocul P+4 prăbușit). Politicile folosite: MultiMode A1, StandUp A3, Crawl A5. Durata clipului: 49.6 s.

![Misiunea, test 1](../results/misiune_test1.jpg)

Ce s-a întâmplat:

- Robotul a mers până la intrarea în bloc și a intrat sub prima placă (gol de 1.15 m) ghemuit.
- În zona ghemuită a stat ~30 s aproape pe loc (de la ~12 s la ~43 s), cu pași foarte mici.
- La ~43 s, la intrarea în golul de 0.75 m, s-a trecut pe politica de târâre. Robotul s-a îndreptat, a deschis brațele, s-a dezechilibrat spre spate și a rămas culcat pe spate, cu picioarele în sus.

Cauze:

1. **Altă variantă de robot la antrenament.** MultiMode (A1) a fost antrenat pe G1 cu cupluri de 300 Nm, iar în misiune robotul are cuplurile realiste (88–139 Nm la picioare). Ghemuit adânc, robotul realist nu mai are forță să facă pașii învățați.
2. **Târârea n-a pornit niciodată din picioare.** Crawl v2 a pornit 90% din episoade din poziții căzute (jumătate pe spate). În misiune, politica primește robotul în picioare, ghemuit, situație pe care n-a văzut-o.
3. **Automatul de stări nu avea pauză la schimbare.** Robotul primea imediat comandă de înaintare, înainte să coboare în patru labe.

Corecturi:

- A6 (Crawl v3) și A7 (MultiMode v2), mai jos;
- în `trace_mission.py`, la intrarea în `TARARE` comanda e zero 2 s (`CRAWL_SETTLE`), ca robotul să coboare pe loc;
- scriptul alege automat cel mai nou antrenament complet (≥1000 de iterații, cu `exported/policy.pt`).

## A6. TRACE-G1-Crawl v3 (pornire din picioare)

Ajustare fină (fine-tune) din Crawl v2 (`2026-12-04_18-27-20/model_2999.pt`), 1500 de iterații. Recompensele sunt aceleași ca la v2. Se schimbă doar pozițiile de start:

| Parametru | v2 | v3 |
|---|---|---|
| `stand_prob` (start în picioare) | 0.1 | 0.3 |
| `prone_prob` (căzut pe burtă, din cele căzute) | 0.5 | 0.85 |
| `tilt_noise` | 0.4 | 0.3 |
| `side_noise` | 0.8 | 0.3 |

Scopul: politica să știe să treacă din picioare în patru labe, fără să cadă pe spate.

### Rezultate

Antrenamentul a continuat numerotarea de la v2 (iterațiile 3000–4499). Durata: 2793.4 s (~46.5 min), 56 300 de pași/s.

| Termen | v2 (final) | v3 (final) |
|---|---|---|
| `crawl_lin_vel` (urmărire viteză, max 1.5) | 1.40 | 1.35 |
| `track_ang_vel_z_exp` (max 1.0) | 0.94 | 0.88 |
| `torso_lift` (max 1.0) | 1.00 | 0.87 |
| `chest_down` (max 0.5) | – | 0.34 |
| `belly_contact` | 0 | −0.003 |
| `feet_high` | – | −0.002 |
| `ceiling` | – | −0.011 |
| Lungimea episodului | 750 | 750 (toate ajung la final) |

### Observații

- Scăderile mici față de v2 sunt de așteptat. În 30% din episoade robotul pornește în picioare și pierde primele secunde coborând în patru labe, timp în care nu înaintează și trunchiul nu e încă în poziție.
- Niciun episod nu se termină înainte de timp. Robotul nu cade într-o stare din care să nu se mai miște.
- Contactul cu burta și picioarele ridicate rămân practic zero, deci mersul în patru labe din v2 s-a păstrat.



### Verificare vizuală (`play`)

Clip de 32.7 s cu 16 roboți. La ~24 s are loc o resetare, după care o parte dintre roboți pornesc în picioare.

![Crawl v3: trecerea din picioare în patru labe (câte 0.25 s între cadre)](../results/crawl_v3_din_picioare.jpg)

- Roboții care pornesc în picioare se lasă în față pe palme și ajung în „mers de urs” în ~1–1.5 s. Niciunul nu cade pe spate. Asta era problema din testul de misiune M1.
- Mersul în patru labe arată la fel ca la v2: bazinul sus, palmele și vârfurile picioarelor pe sol.
- Un robot pornit pe spate a avut nevoie de mai multe secunde să se întoarcă. Pornirea pe spate e acum rară la antrenament (15% din căzături). Sub placă politica de târâre se întoarce singură, doar că mai încet. Robotul nu are loc să se ridice acolo, așa că automatul de stări nu trece pe ridicare.

## A7. TRACE-G1-MultiMode v2 (robotul realist)

Ajustare fină din MultiMode v1 (`2026-12-03_00-10-49/model_2999.pt`), 1500 de iterații, pe `G1_REALISTIC_CFG` (aceleași cupluri ca în misiune). Recompensele și comenzile sunt neschimbate.

Scopul: mersul ghemuit să funcționeze cu motoarele reale.

### Rezultate

Iterațiile 3000–4499, în continuarea lui v1. Durata: 3896.9 s (~65 min), ~37 000 de pași/s. E mai lent decât Crawl, din cauza terenului cu plăci și a scannerelor.

Valori la final (media ultimelor ~15 iterații), față de v1:

| Mărime | v1 (G1 cu 300 Nm) | v2 (G1 realist) |
|---|---|---|
| Recompensă medie | 23.2 | ~33.2 |
| Recompensa de înălțime (max 1.0) | ~0.61 | ~0.84 |
| Eroarea de înălțime | ~0.045 m | ~0.025 m |
| Urmărirea vitezei liniare (max 1.0) | – | ~0.84 |
| Eroarea de viteză liniară | ~0.20 m/s | ~0.19 m/s |
| Eroarea de rotație | ~0.64 rad/s | ~0.50 rad/s |
| Nivel teren (curriculum) | 5.70 | 5.54 |
| Căderi (`base_contact`) | ~2.4% | ~1.9% |
| Deviația standard a acțiunilor | 1.39 | 1.32 |

### Observații

- Cu motoarele realiste politica e **mai bună** decât v1, nu mai slabă. Cele 1500 de iterații în plus au contat mai mult decât pierderea de cuplu.
- Ținerea înălțimii comandate s-a îmbunătățit cel mai mult (eroarea a scăzut aproape la jumătate). Asta contează exact pentru mersul ghemuit sub plăci, unde v1 se bloca în testul M1.
- Nivelul de teren a scăzut puțin (5.70 → 5.54). Cu cuplu mai mic, câțiva roboți nu mai urcă la cele mai grele terenuri.
- Deviația acțiunilor rămâne mare (1.32), deci politica încă explorează.



## M2. Al doilea test de misiune (MultiMode v2 + Crawl v3)

Sub prima placă (spațiu liber 1.15 m), MultiMode v2 nu mai stă pe loc, dar înaintează **în genunchi**, cu brațele ridicate spre placă. Pentru 1.15 m, un G1 de 1.32 m trebuie să coboare bazinul la ~0.55 m. Cu cuplul realist de la genunchi (139 Nm), politica a găsit că sprijinul pe genunchi e mai ușor decât un mers ghemuit adânc. Mersul în genunchi e însă lent, iar genunchii și brațele riscă să lovească dărâmăturile și placa.

Decizie: sub orice placă mai joasă de **1.20 m** robotul trece direct în „mers de urs” (Crawl v3), care încape sub 0.65 m și e stabil. Mersul ghemuit cu MultiMode rămâne pentru goluri de 1.2–1.45 m, unde e nevoie doar de o aplecare ușoară. Pragul e parametrul `--crawl_below` din `trace_mission.py` (înainte era 0.95 m).

## M3. Al treilea test de misiune (prag de târâre 1.20 m)

Robotul a trecut corect în târâre la intrarea în bloc (`t = 11.16 s`, spațiu liber 1.15 m), a stat pe loc și s-a lăsat în patru labe. Apoi:

```
t= 15.54 s  TARARE -> RIDICARE  (a ieșit de sub placă)
t= 15.62 s  RIDICARE -> TARARE  (tavan prea jos pentru ridicare)
t= 17.72 s  TARARE -> RIDICARE  (a ieșit de sub placă)
t= 17.80 s  RIDICARE -> TARARE  (tavan prea jos pentru ridicare)
```

Robotul era încă în fața intrării, dar scriptul a crezut că a ieșit de sub placă. A comutat de două ori pe politica de ridicare, s-a dezechilibrat, s-a abătut lateral și a căzut pe o parte lângă dărâmături.

Cauza: spațiul liber era citit din scannerul de tavan prins de trunchi (`ray_alignment="yaw"`). În patru labe trunchiul e aproape orizontal, așa că orientarea și poziția grilei de raze nu mai sunt cele de la mers. Scannerul nu mai vedea placa și raporta „cer liber”.

Corectura: automatul de stări calculează spațiul liber din geometria scenei (aceleași cutii ca pentru cameră). Ia cea mai joasă placă deasupra robotului și până la 1.6 m în față, pe direcția spre țintă, pe trei linii (centru și ±0.3 m). Valorile pe axa coridorului:

| x [m] | Zonă | Spațiu liber în față | Stare |
|---|---|---|---|
| < −12 | stradă | ∞ | MERS |
| −11.5 … −6.5 | prima placă | 1.15 m | TÂRÂRE |
| −6 … −0.5 | golul jos | 0.75 m | TÂRÂRE |
| ≥ 0 | camera | 2.30 m | RIDICARE după 2 s, apoi MERS |

Între cele două plăci (x ≈ −5) e o fâșie de 1 m cu cer liber deasupra. Placa joasă e însă deja în fața robotului, deci nu mai apare comutarea greșită.

Politica de mers (MultiMode) primește în continuare scannerul ca observație. Ea e folosită doar în picioare, unde scannerul funcționează corect.

## M4. Al patrulea test de misiune (spațiu liber din geometrie)

- Comutările greșite din M3 au dispărut. Robotul trece în târâre o singură dată, la intrarea în bloc.
- Până la intrare robotul merge încet: ~5.5 m în ~30 s (~0.2 m/s), deși i se comandă 0.6 m/s. Trebuie verificat cu jurnalul nou (vezi mai jos).
- La trecerea în târâre robotul s-a aplecat în față, apoi s-a răsucit și a rămas **șezând**, cu fața spre cameră. Politica de târâre n-a văzut niciodată poziția șezând și nu a mai ieșit din ea.

![Misiunea, test 4: răsturnat după trecerea în târâre](../results/misiune_test4_rasturnat.jpg)

Modificări în `trace_mission.py`:

1. **Detectarea răsturnării în târâre.** Se calculează cât de mult privește pieptul spre sol (`piept_jos`, ~1 în patru labe, ~0 în picioare sau șezând, negativ pe spate). Dacă robotul e jos (h < 0.45 m) și `piept_jos` < 0.3 timp de 1.5 s, trece pe politica de ridicare. După ce stă 1 s în picioare, reia târârea.
2. **Ieșirea din ridicare** se face doar după ce robotul stă în picioare. Sub o placă unde nu se poate ridica, revine la târâre după 4 s.
3. **Coborârea în patru labe** se face cu o comandă mică înainte (0.1 m/s), nu cu zero. Așa arată și pornirile din picioare de la antrenament, unde comanda e aproape mereu nenulă.
4. **Jurnal de diagnostic:** în consolă apare un rând pe secundă cu starea, poziția, înălțimea bazinului, verticalitatea, `piept_jos`, spațiul liber, viteza reală și comanda. Aceleași coloane sunt și în CSV.

## M5. Al cincilea test de misiune (jurnal de diagnostic)

Fragment din jurnal:

```
t= 9.10 MERS    x=4.74 h=0.78 vertical=1.00 piept_jos=-0.00 liber=9.99 v=0.52 cmd=(0.60, 0.06)
t=10.12 MERS    x=5.33 h=0.75 vertical=1.00 piept_jos= 0.02 liber=1.41 v=0.56 cmd=(0.35, 0.05)
t=10.22 s  MERS -> TARARE  (spațiu liber 1.15 m)
t=11.14 TARARE  x=6.07 h=0.19 vertical=0.53 piept_jos=-0.91 liber=1.15 v=1.25 cmd=(0.10, 0.00)
t=13.70 s  TARARE -> RIDICARE  (răsturnat (piept_jos=-0.78), mă ridic și reiau)
t=15.22 RIDICARE x=7.44 h=0.72 vertical=0.90 piept_jos=-0.47 v=0.03
t=16.24 RIDICARE x=7.33 h=0.42 vertical=0.82 piept_jos= 0.75 v=1.08
```

- **Mersul e bun:** ~0.55 m/s la o comandă de 0.6 m/s. Încetineala din M4 nu mai apare.
- **Căderea:** robotul a intrat în târâre în plin mers (0.56 m/s). Politica de târâre s-a împiedicat de o bucată mică de moloz de la intrarea în bloc și, într-o secundă, a căzut pe spate (`piept_jos = −0.91`).
- **Detectarea răsturnării a funcționat.** Politica de ridicare l-a pus în picioare (h = 0.72 m), dar a căzut din nou, de data asta în față.

Cauze:

1. Crawl a fost antrenat doar pe podea perfect plată. În misiune, la intrare e moloz de 3–8 cm.
2. La antrenament, roboții porneau din picioare de pe loc. În misiune robotul vine din mers, cu ~0.5 m/s.

Corecturi:

- în script, robotul **se oprește în picioare** 1 s în fața plăcii (`STOP_TIME`), apoi trece în târâre;
- **Crawl v4** (A8), mai jos.

## A8. TRACE-G1-Crawl v4 (moloz și pornire din mers)

Ajustare fină din Crawl v3 (`2026-12-04_21-24-20/model_4498.pt`), 1500 de iterații. Recompensele sunt neschimbate.

| Ce se schimbă | v3 | v4 |
|---|---|---|
| Teren | podea plată | 60 de dale de 8 × 8 m: 75% cu moloz mărunt, 25% plate |
| Moloz | – | 10–70 de bucăți pe dală (după dificultate), 8–35 × 8–30 cm, 3–8 cm înălțime (15% până la 10 cm), ca în misiune |
| Pornire în picioare | de pe loc | cu viteză înainte de 0–0.6 m/s |

Terenul e în `trace_isaac/tasks/crawl/terrain.py` (`DebrisFieldCfg`). Viteza la pornire e parametrul `stand_speed_range` din `reset_fallen`.

### Rezultate

Folderul este `2026-12-05_02-34-21`. Folderele `2026-12-05_02-20-09` … `2026-12-05_02-31-12` sunt pornirile oprite din cauza checkpoint-ului greșit (`model_4499.pt`). Iterațiile 4499–5997, în continuarea lui v3. Ultimul model e `model_5997.pt`. Durata: 2874.0 s (~48 min), ~53 600 de pași/s.

| Termen | v3 (podea plată) | v4 (moloz + pornire din mers) |
|---|---|---|
| Recompensă medie | 44.7 | 39.1 |
| `crawl_lin_vel` (max 1.5) | 1.35 | 1.22 |
| `track_ang_vel_z_exp` (max 1.0) | 0.88 | 0.80 |
| `torso_lift` (max 1.0) | 0.87 | 0.87 |
| `chest_down` (max 0.5) | 0.34 | 0.36 |
| `belly_contact` | −0.003 | −0.007 |
| `feet_high` | −0.002 | −0.002 |
| Lungimea episodului | 750 | 750 (toate ajung la final) |
| Deviația standard a acțiunilor | 0.58 | 0.74 |

### Observații

- Pe moloz urmărirea vitezei scade cu ~10% (1.35 → 1.22). E de așteptat: politica nu vede terenul (nu are scanner) și pașii se mai opresc în pietre.
- Poziția în patru labe s-a păstrat: trunchiul la aceeași înălțime, pieptul spre sol, contactul cu burta aproape zero.
- Niciun episod nu se termină înainte de timp, deși 30% dintre roboți pornesc din mers și pe moloz.
- Deviația acțiunilor a crescut (0.58 → 0.74): pe terenul nou politica explorează din nou mai mult.



## Cele patru moduri de deplasare ale misiunii

Robotul își alege singur modul după spațiul liber de deasupra și din fața lui (calculat din geometria scenei):

| Mod | Politică | Spațiu liber | Comandă |
|---|---|---|---|
| 1. MERS (în picioare) | MultiMode | ≥ 1.45 m | 0.6 m/s |
| 2. GHEMUIT | MultiMode (înălțimea bazinului coborâtă după tavan) | 1.0–1.45 m | 0.35 m/s |
| 3. PATRU_LABE (târâre „ca animalele”) | Crawl | < 1.0 m | oprire 1 s, coborâre 2 s, apoi 0.3 m/s |
| 4. RIDICARE după cădere | StandUp sau Crawl | după spațiu | – |

Ridicarea după cădere ține cont de spațiu:

- dacă are loc să stea în picioare (≥ 1.45 m), StandUp îl ridică și reia mersul;
- dacă a căzut sub o placă, se ridică doar în patru labe, cu Crawl. Politica a fost antrenată să se întoarcă de pe spate pe burtă și să se ridice pe palme (A6). Ridicarea în picioare reîncepe când iese în cer liber;
- dacă StandUp nu reușește în 4 s și tavanul e jos, revine în patru labe.

În scena misiunii: strada e mod 1, placa de 1.15 m e mod 2, golul de 0.75 m e mod 3, iar camera cu victima (2.3 m) e din nou mod 1.

## A9. TRACE-G1-MultiMode v3 (mers ghemuit pe tălpi)

Ajustare fină din MultiMode v2 (`2026-12-04_23-01-05/model_4498.pt`), 1500 de iterații. Motivul: în M2, sub placa de 1.15 m, robotul înainta în genunchi, cu brațele ridicate.

| Schimbare | v2 | v3 |
|---|---|---|
| `knee_contact` (genunchi pe sol, `undesired_contacts`) | – | −1.0 |
| `joint_deviation_arms` | −0.1 | −0.2 |

### Rezultate

Folderul este `2026-12-13_20-43-12`. Iterațiile 4499–5997, în continuarea lui v2. Ultimul model e `model_5997.pt`. Durata: ~68.5 min, ~36 900 de pași/s.

Logul din consolă s-a pierdut (fereastra a fost închisă). Valorile sunt citite din fișierul TensorBoard cu `isaac/scripts/rezumat_antrenament.py`, media ultimelor 10 iterații:

| Termen | v2 | v3 |
|---|---|---|
| Recompensă medie | 33.17 | 34.04 |
| `track_lin_vel_xy_exp` | 0.841 | 0.848 |
| `track_ang_vel_z_exp` | 1.018 | 1.069 |
| `track_base_height_exp` | 0.838 | 0.864 |
| Eroare de viteză xy (m/s) | 0.190 | 0.182 |
| Eroare de înălțime (m) | 0.024 | 0.029 |
| `knee_contact` (−1.0) | nemăsurat | −0.0018 |
| `joint_deviation_arms` | −0.137 (pondere −0.1) | −0.211 (pondere −0.2) |
| Abaterea brațelor, fără pondere | 1.37 | 1.05 (−23%) |
| Rată de reușită | 98.9% | 99.2% |
| Căderi (`base_contact`) | 1.9% | 1.9% |
| Nivel mediu de teren (curriculum) | 5.55 | 5.40 |
| Lungimea episodului | 995 | 992 |
| Deviația standard a acțiunilor | 1.32 | 1.27 |

### Observații

- **Genunchii aproape nu mai ating solul.** `knee_contact` de −0.0018 pe secundă, cu ponderea −1, înseamnă un genunchi pe sol în ~0.2% din timp.
- **Brațele stau cu 23% mai aproape de poziția normală.** Ponderea s-a dublat, dar abaterea a scăzut de la 1.37 la 1.05.
- **Mersul nu s-a stricat.** Urmărirea vitezei și a rotației e puțin mai bună. Rata de reușită și căderile sunt la fel.
- **Ghemuitul e la fel de precis.** Eroarea de înălțime a crescut cu 5 mm (2.4 → 2.9 cm), adică robotul nu mai „trișează” coborând pe genunchi.
- Verificarea vizuală se face în misiune, sub placa de 1.15 m (testul M2).

## M6. Al șaselea test de misiune (MultiMode v3 + Crawl v4)

Robotul ajunge la victimă și se oprește lângă ea, în picioare. Două lucruri nu arată bine:

- **în patru labe „merge cu capul”**: ține fundul sus și capul aproape de sol, nu stă pe mâini și pe genunchi.
  Cauza: `torso_lift` răsplătea doar înălțimea taliei (originea `torso_link`), iar cel mai ieftin mod de a o
  ridica e cu fundul sus. Nimic nu cerea ca umerii și capul să fie sus.
- **se ridică brusc** la ieșirea de sub placă: StandUp v2 are voie să urce bazinul cu până la 0.8 m/s, iar
  misiunea schimba politica de la un pas la altul, deci articulațiile săreau din postura de târâre în cea de ridicare.

Corecturi: Crawl v5 (A10), StandUp v3 (A11) și o tranziție lină între politici în misiune.

## A10. TRACE-G1-Crawl v5 (patru labe pe mâini și genunchi)

Ajustare fină din Crawl v4 (`2026-12-05_02-34-21/model_5997.pt`), 2000 de iterații. Termeni noi:

| Termen | Pondere | Ce face |
|---|---|---|
| `shoulders_lift` | +1.5 | umerii (0.30 m pe axa trunchiului) ridicați pe brațe: 0 la 0.15 m, 1 la 0.35 m |
| `head_below_waist` | −8.0 | umerii mai jos decât talia cu peste 5 cm (fundul sus, capul jos) |
| `head_clearance` | −15.0 | creștetul capului (estimat) sub 0.20 m |
| `knee_support` | +0.25 | fiecare genunchi pe sol (sprijin pe mâini și genunchi, picioarele flexate) |

Restul (plafonul de 0.65 m, `torso_lift`, `belly_contact`, molozul) rămâne ca în v4.

### Rezultate

Folderul este `2026-12-14_18-06-29`. Iterațiile 5998–7996, în continuarea lui v4. Ultimul model e `model_7996.pt`. Durata: 5146.9 s (~86 min), ~38 100 de pași/s.

| Termen | v4 | v5 |
|---|---|---|
| Recompensă medie | 39.1 | 48.0 (are termeni pozitivi în plus) |
| `crawl_lin_vel` (max 1.5) | 1.22 | 0.83 |
| `track_ang_vel_z_exp` (max 1.0) | 0.80 | 0.62 |
| `torso_lift` (max 1.0) | 0.87 | 0.88 |
| `shoulders_lift` (max 1.5) | – | 1.41 (umerii sus 94% din timp) |
| `head_below_waist` | – | −0.019 (umerii sub talie în medie ~2 mm peste toleranță) |
| `head_clearance` | – | −0.018 (capul aproape niciodată sub 0.20 m) |
| `knee_support` | – | 0.000 (genunchii nu ating solul) |
| `chest_down` (max 0.5) | 0.36 | 0.43 |
| `belly_contact` | −0.007 | −0.001 |
| `feet_high` | −0.002 | −0.011 |
| Rată de reușită | – | 96.7% |
| Lungimea episodului | 750 | 750 (toate ajung la final) |
| Deviația standard a acțiunilor | 0.74 | 0.92 |

### Observații

- **Capul și umerii stau sus.** Postura „fundul sus, capul jos” a dispărut aproape complet.
- **Genunchii nu ating solul.** Recompensa de +0.25 a fost prea mică față de costul de a coborî bazinul. Robotul
  a ales sprijinul pe mâini și pe tălpi, cu picioarele flexate. Se verifică vizual dacă postura arată bine.
- **Merge mai încet:** urmărirea vitezei scade de la 81% la 55% din maxim, iar a rotirii de la 80% la 62%.
  Un robot nemișcat ar lua ~59% și ~77%, deci v5 stă mai mult pe loc (observat abia la M8). Pentru misiune, viteza comandată în patru labe (0.3 m/s) poate fi prea mare.


## A11. TRACE-G1-StandUp v3 (ridicare lentă)

Ajustare fină din StandUp v2 (`2026-12-03_19-07-12/model_4498.pt`), 1500 de iterații.

| Schimbare | v2 | v3 |
|---|---|---|
| Viteza verticală maximă a bazinului (`vertical_overspeed`) | 0.8 m/s, pondere −2 | 0.4 m/s, pondere −4 |
| Schimbarea bruscă a acțiunilor (`action_rate_l2`) | −0.01 | −0.03 |
| Căderi pe burtă (poziția de ieșire din târâre) | 50% | 70% |

În misiune, la orice schimbare de politică, acțiunea trece liniar de la ultima acțiune a politicii vechi la cea
nouă în 0.6 s (`BLEND_TIME` din `trace_mission.py`). Timpul maxim de ridicare sub tavan jos crește de la 4 la 5 s.

### Rezultate

Folderul este `2026-12-15_00-59-00`. Iterațiile 4499–5997, în continuarea lui v2. Ultimul model e `model_5997.pt`. Durata: 2696.0 s (~45 min), ~59 000 de pași/s.

| Termen | v2 | v3 |
|---|---|---|
| Recompensă medie | 43.3 | 41.9 (penalizări mai mari) |
| `height_progress` (max 2) | 1.92 | 1.92 |
| `pelvis_upright` (max 1) | 0.95 | 0.97 |
| `torso_upright` (max 1) | – | 0.94 |
| `standing_bonus` (max 2) | 1.86 | 1.86 (~93% din timp în picioare) |
| `vertical_overspeed` | −0.016 (prag 0.8 m/s, pondere −2) | −0.035 (prag 0.4 m/s, pondere −4) |
| Depășirea pragului, fără pondere | 0.008 | 0.009 |
| `arm_pose_standing` | −0.50 | −0.45 |
| `leg_pose_standing` | −0.04 | −0.04 |
| Deviația standard a acțiunilor | 0.79 | 0.56 |

### Observații

- **Urcă mai încet, la fel de sigur.** Pragul de viteză verticală e la jumătate (0.4 m/s), iar depășirea lui e cât era
  la v2 peste 0.8 m/s, deci vârfurile de viteză au scăzut mult. Timpul petrecut în picioare rămâne ~93%.
- **Mișcări mai calme:** deviația standard a acțiunilor scade de la 0.79 la 0.56, brațele stau puțin mai aproape de corp.
- Verificarea vizuală se face în misiune, la ieșirea de sub placă (împreună cu tranziția lină de 0.6 s).


## M7. Al șaptelea test de misiune (MultiMode v3 + Crawl v5 + StandUp v3)

Politicile încărcate: MultiMode `2026-12-13_20-43-12`, StandUp `2026-12-15_00-59-00`, Crawl `2026-12-14_18-06-29`.

Mersul și mersul ghemuit merg bine (x = 0 → 11 m în 24 s, bazinul coborât la 0.60 m sub placa de 1.15 m).
La placa de 0.75 m (t = 24.2 s) robotul trece în patru labe și **cade pe spate**:

| t [s] | x [m] | y [m] | h bazin [m] | piept_jos | Ce se întâmplă |
|---|---|---|---|---|---|
| 23.4 | 10.96 | −0.22 | 0.60 | −0.02 | comanda e 0, dar robotul încă merge cu 0.33 m/s |
| 24.4 | 11.14 | −0.16 | 0.66 | 0.14 | intră în patru labe, viteza crește la 0.56 m/s |
| 25.4 | 10.51 | 0.55 | 0.20 | −0.18 | a căzut înapoi și într-o parte (0.6 m înapoi, 0.7 m lateral) |
| 26.4 | 10.50 | 0.56 | 0.20 | −0.64 | pe spate |
| 27.5–54.5 | 10.40 | 0.62 | 0.19 | 0.33 | șezând, nemișcat, comanda (0, −0.5) |

Cauzele:

- **a intrat în patru labe încă în mers** (0.33 m/s): oprirea cerea doar spațiu liber mic timp de 1 s, nu și viteză mică;
- **amestecul de acțiuni** (0.6 s) dintre mers și târâre, adăugat pentru ridicare, a dat o postură la jumătate între cele
  două, care dezechilibrează;
- **Crawl v5 coboară mai greu din picioare**: genunchii nu ating solul (`knee_support` = 0), iar doar 30% din
  episoadele de antrenament pornesc în picioare;
- **a rămas blocat**: după cădere era întors cu spatele spre țintă, comanda de înaintare devenea 0 (`cos` negativ), iar
  la viteză 0 politica stă pe loc. Starea „răsturnat” nu s-a declanșat, pentru că `piept_jos` = 0.33 e peste pragul 0.3.

Corecturi în misiune (`trace_mission.py`):

- intră în patru labe doar după ce e aproape oprit (sub 0.15 m/s, `STOP_SPEED`);
- amestecul de acțiuni se face doar spre mers sau ridicare, nu spre patru labe;
- în patru labe comanda înainte nu scade sub 0.1 m/s (`CRAWL_MIN_VX`), deci se poate întoarce;
- dacă nu se mișcă 4 s în patru labe (`STUCK_TIME`): se ridică dacă are loc, altfel reia coborârea.

Corectura în antrenament: Crawl v6 (A12).

### M7b. Retest doar cu corecturile din script (aceleași politici)

- **Nu mai cade pe spate.** Intră în patru labe la t = 28.3 s și ajunge cu pieptul în jos (`piept_jos` 0.99, bazinul la 0.36 m).
- **Coborârea e încă agitată:** bazinul urcă întâi la 0.73 m, robotul alunecă 0.8 m lateral și atinge 0.76 m/s.
- **Oprirea a durat 5 s:** la comanda 0, mersul ghemuit încă alunecă înainte cu 0.11–0.17 m/s, deci pragul de 0.15 m/s
  era rar ținut 1 s, iar robotul a intrat 0.7 m sub placă înainte să se lase jos. Corectură: așteaptă cel mult 2 s
  (`STOP_MAX`), apoi coboară oricum.

## A12. TRACE-G1-Crawl v6 (coborâre prin îngenunchere, fără căderi pe spate)

Ajustare fină din Crawl v5 (`2026-12-14_18-06-29/model_7996.pt`), 1500 de iterații.

| Schimbare | v5 | v6 |
|---|---|---|
| Episoade care pornesc în picioare | 30% | 50% |
| `chest_up` (pieptul orientat în sus) | – | −2.0 |
| `knee_support` (genunchi pe sol) | +0.25 | +1.0 |

### Rezultate

Antrenamentul s-a oprit prima dată după 154 de iterații (`2026-12-17_02-28-02`, ultimul model `model_8150.pt`) și a
fost continuat din `model_8150.pt` cu încă 1346 de iterații, până la `model_9495.pt`. A doua parte: 3668.8 s (~61 min),
~36 400 de pași/s.

| Termen | v5 | v6 |
|---|---|---|
| Recompensă medie | 48.0 | 48.8 |
| `crawl_lin_vel` (max 1.5) | 0.83 | 0.86 |
| `track_ang_vel_z_exp` (max 1.0) | 0.62 | 0.67 |
| `torso_lift` (max 1.0) | 0.88 | 0.89 |
| `shoulders_lift` (max 1.5) | 1.41 | 1.45 (umerii sus 97% din timp) |
| `head_below_waist` | −0.019 | −0.009 |
| `head_clearance` | −0.018 | −0.017 |
| `chest_up` | – | −0.007 (aproape niciodată pe spate) |
| `knee_support` | 0.000 | 0.001 (genunchii tot nu ating solul) |
| `chest_down` (max 0.5) | 0.43 | 0.45 |
| Rată de reușită | 96.7% | 53.3% |
| Lungimea episodului | 750 | 750 |
| Deviația standard a acțiunilor | 0.92 | 0.98 |

### Observații

- **Nu mai stă pe spate**, iar umerii și capul stau sus, chiar dacă jumătate din episoade pornesc acum în picioare.
- **Genunchii tot nu ating solul.** Contactul genunchiului e un semnal 0 sau 1: politica nu primește nimic până nu
  pune deja genunchiul jos, deci nu are de unde afla că merită. Corectura e o recompensă continuă (A13).
- **Rata de reușită (53%) nu e relevantă la patru labe.** `Metrics/success_rate` din Isaac Lab compară comanda cu
  viteza din cadrul bazinului, care în patru labe e înclinat spre sol. Viteza reală de mers se citește din
  `crawl_lin_vel`, calculat în cadrul de târâre. La fel se citește și valoarea de 96.7% de la v5.
- Viteza și rotirea sunt puțin mai bune decât la v5.

## A13. TRACE-G1-Crawl v7 (genunchii jos, cu recompensă continuă)

Ajustare fină din Crawl v6 (`2026-12-30_18-53-14/model_9495.pt`), 1500 de iterații.

| Schimbare | v6 | v7 |
|---|---|---|
| `knees_low` (genunchii coborâți: 0 la 0.35 m, 1 la 0.08 m) | – | +2.0 |

### Rezultate

Folderul este `2026-12-30_20-40-09`, ultimul model `model_10994.pt`, durata ~65.6 min. Valorile sunt media ultimelor
10 puncte, citite cu `rezumat_antrenament.py`.

| Termen | v6 | v7 |
|---|---|---|
| `crawl_lin_vel` (max 1.5) | 0.84 | 1.01 |
| `track_ang_vel_z_exp` (max 1.0) | 0.66 | 0.60 |
| `knees_low` (max 2.0) | – | 1.24 (genunchii la ~0.18 m în medie, estimat din recompensă) |
| `knee_support` | 0.001 | 0.001 (genunchii tot nu ating solul) |
| `shoulders_lift` (max 1.5) | 1.46 | 1.48 |
| `torso_lift` (max 1.0) | 0.92 | 0.88 |
| `head_below_waist` | −0.009 | −0.003 |
| `joint_deviation_hip` | −0.077 | −0.161 |
| `action_rate_l2` | −0.617 | −0.680 |
| Deviația standard a acțiunilor | 0.98 | 1.03 |

### Observații

- **Aproape nu merge.** Un robot care stă pe loc ia deja ~0.88 la `crawl_lin_vel` și ~0.77 la rotire, deci 1.01 și 0.60
  nu înseamnă mers. Testul M8 confirmă: robotul rămâne nemișcat.
- **Genunchii sunt coborâți, dar nu puși pe sol.** Robotul merge tot pe mâini și tălpi, cu picioarele flexate.
- Mișcările sunt puțin mai bruște, iar șoldurile se abat mai mult de la poziția neutră. Postura se verifică vizual.

## M8. Al optulea test de misiune (MultiMode v3 + Crawl v7 + StandUp v3)

Mersul și mersul ghemuit merg bine. La t = 25.3 s robotul coboară în patru labe fără să cadă, în postura dorită
(spatele orizontal, capul sus, mâinile pe sol, picioarele flexate), apoi **rămâne nemișcat** la x = 11.33, y = −0.74,
la comanda (0.26 m/s, 0.5 rad/s). Reluarea așezării după 4 s nu ajută. În fața lui nu e niciun obstacol.

Cauza e în recompense. Comanda de viteză pornea de la 0, iar `crawl_lin_vel` = exp(−eroare²/0.25²) dă puncte și pe loc:

| | Pe loc (calculat) | v4 | v5 | v6 | v7 |
|---|---|---|---|---|---|
| `crawl_lin_vel` (max 1.5) | 0.88 | 1.22 | 0.83 | 0.84 | 1.01 |
| `track_ang_vel_z_exp` (max 1.0) | 0.77 | 0.80 | 0.62 | 0.66 | 0.60 |

De la v5, recompensele de postură au făcut statul pe loc mai avantajos decât mersul. Coborârea e și ea bruscă:
bazinul atinge 1.62 m/s și se mută 0.55 m lateral.

## A14. TRACE-G1-Crawl v8 (patru labe, cu mers)

Ajustare fină din Crawl v7 (`2026-12-30_20-40-09/model_10994.pt`), 1500 de iterații.

| Schimbare | v7 | v8 |
|---|---|---|
| `crawl_progress` (fracția din viteza comandată; pe loc = 0) | – | +3.0 |
| `turn_progress` (la fel, pentru rotire) | – | +1.0 |
| `pelvis_overspeed` (bazinul peste 0.8 m/s) | – | −2.0 |
| `knees_low` | +2.0 | +1.0 |
| Comanda înainte | 0–0.4 m/s | 0.1–0.4 m/s |
| `entropy_coef` | 0.008 | 0.004 |

Configurația a trecut `check_task.py`, dar **nu a fost antrenată**: am schimbat abordarea (A15).

## A15. Patru labe fără antrenament: coborâre fixă + ciclu calculat

După șapte versiuni de Crawl, descrierea mișcării prin recompense a tot lăsat scurtături (capul jos, apoi statul pe
loc). Noua abordare dă robotului mișcarea gata calculată (`isaac/trace_isaac/quad_gait.py` și `quad_gait.npz`):

- **coborârea:** ghemuit adânc -> mâinile pe sol -> patru labe, prin poziții fixe, cu treceri line (~2.7 s);
- **mersul:** picior stâng, mână stângă, picior drept, mână dreaptă; țintele vin din cinematică inversă, iar
  direcția se corectează prin pași mai lungi pe o parte;
- **redresarea:** dacă se răstoarnă, politica Crawl v7 (bună la postură) îl aduce înapoi în patru labe.

Parametrii au fost căutați automat în MuJoCo (metoda entropiei încrucișate), pe modelul G1 cu 37 de articulații din
MuJoCo Menagerie, cu rigiditățile, amortizările și cuplurile din Isaac și cu trasee de moloz schimbate la fiecare pas.

### Verificare în MuJoCo (nu în Isaac)

| Test | Rezultat |
|---|---|
| Geometria din `site.py`, de la x = 11.2 la 17.6 m, coborâre inclusă, frecare 0.6–1.0, 40 de porniri | 36 din 40 reușite |
| Tunel de 0.75 m cu moloz de aproximativ aceeași densitate, trasee nevăzute | 15 din 24 |
| Același tunel, cu moloz de ~4 ori mai des | 2 din 24 |
| Durata trecerii în geometria din `site.py` | ~20 s |
| Viteza maximă a bazinului la coborâre, la trecerile reușite | 0.47–0.94 m/s (Crawl v7 în Isaac: 1.62 m/s) |

### M9. Primul test în Isaac

Robotul ajunge jos lângă a doua placă, apoi **cade pe o parte**, la vreo 1 m în dreapta axei (observat din captură;
logul nu a fost încă analizat). Ipoteza, verificată în MuJoCo: se oprește din mers cu un picior mai în față, iar
coborârea fusese reglată cu tălpile paralele. Pe porniri variate (viteză, înclinare, rotire, decalaj), 160 de încercări:

| Decalajul tălpilor la pornire | Coborârea inițială | Coborârea reoptimizată |
|---|---|---|
| sub 0.05 m | 154 | 155 |
| sub 0.10 m | 152 | 158 |
| sub 0.20 m | 131 | 141 |

Corecturi: coborârea a fost reoptimizată și păstrează o parte din decalaj până pune mâinile jos; misiunea așteaptă ca
tălpile să fie la cel mult 6 cm una față de alta (cel mult 5 s); redresarea pornește și dacă ajunge pe spate în timpul
coborârii. Traseul complet din tabelul de sus dă acum 35 din 40, practic la fel. Misiunea salvează și un jurnal
`*_patru_labe.npz`, cu care căderea poate fi reprodusă în MuJoCo.

### M10. Trece pe sub placă în patru labe; ridicarea e recalculată

Al doilea test în Isaac: robotul **trece pe sub placă în patru labe** (observat de operator, fără log). Rămâne ridicarea,
care arată ciudat: politica StandUp a fost antrenată să se ridice după căderi, nu din patru labe.

Ridicarea din patru labe e acum tot o traiectorie calculată (~6 s cu oprirea): picioarele vin sub el cu pași mici, cu
mâinile pe sol, apoi ghemuit și în picioare, cu echilibrare din glezne. Rezultate în MuJoCo, pornind din mers, cu frecare
0.6–1.0 și masă −4…+6 %:

| Verificare | Rezultat |
|---|---|
| Ajunge în picioare | 80 din 80 |
| Rămâne în picioare încă 2.5 s, fără altă politică | 60 din 60 |
| Viteza bazinului la ridicare | vârf mediu 0.83 m/s, maxim 1.07–1.13 m/s |

Netestat în MuJoCo: ridicarea pe moloz și preluarea de către MultiMode. Politica StandUp rămâne pentru căderi și ca
rezervă dacă traiectoria eșuează.

### M11. Test cu ridicarea calculată

Observat de operator: misiunea pare să meargă, inclusiv ridicarea din patru labe. Fără log și fără clip salvate; ajungerea
la victimă fără căderi rămâne de confirmat cu o rulare înregistrată. După testele din MuJoCo (35 din 40 de treceri pe
sub placă), sunt de așteptat și rulări nereușite.

Limite: pe moloz des se răstoarnă; redresarea cu politica Crawl nu e inclusă în test; contactele din PhysX pot da alt
rezultat. După M10 și M11 rămâne așa, fără o corecție antrenată
peste ciclu; Crawl v8 (A14) nu se mai antrenează.

### M12. Primele rulări cu decorul realist

Decorul e doar vizual; fizica și scanerele folosesc aceleași piese simple ca înainte.

- **Rularea 1**: oprire la pornirea fizicii (`Used null prim`), cel mai probabil din cauza copacilor cu `PointInstancer`.
  Corecție: copaci din mesh-uri simple, iar decorul se adaugă după pornirea fizicii.
- **Rularea 2** (31.12.2026): fizica pornește și decorul se construiește, dar logul se oprește la `t=0.00`, după circa
  2 minute de încărcat materiale. Texturile oamenilor nu se găsesc: Isaac Lab rescrie căile din modelul descărcat în căi
  locale absolute, iar codul le lipea după adresa serverului. Corecție: căile absolute rămân neschimbate, texturile
  materialelor proprii se descarcă o singură dată pe disc, iar misiunea pornește abia după ce s-au încărcat materialele.
- **Rularea 3**: decorul se vede bine (observat de operator); încărcarea durează mult.

### M13. Căutarea a două victime (verificată în afara Isaac)

Se adaugă a doua cameră, a doua victimă, un calorifer cald ca sursă falsă, căutarea (`search.py`) și camera robotului în dreapta.
Politicile și traseul până în prima cameră nu se schimbă; din geometria veche s-a înlocuit doar peretele din capăt.

- Robot cinematic în camerele reale (viteză, derivă și direcție cu erori), 25 de porniri: **25 din 25** găsesc ambele victime,
  resping caloriferul și spun corect cine răspunde; 57–88 s de căutare; centrul robotului la cel puțin 0.54 m de obstacole.
- Scriptul întreg, cu un robot simulat simplificat în locul Isaac: de la start la raport în 118 s, fără erori.
- **În Isaac: netestat.** De urmărit: întoarcerea pe loc cu politica de mers, mersul printre obiecte, fluiditatea cu două camere.

### M14. Ajutor pentru victime, raport de risc, sunet, uniformă și salvatori (verificat în afara Isaac)

Fără antrenament nou. După ce găsește o victimă, robotul o întreabă dacă aude, numără bătăile, măsoară respirația 16 s și dă o
prioritate după regulile START. Victimei conștiente îi lasă pachetul (0.40 kg), celei care nu răspunde o lumină (0.10 kg).
Apoi trimite raportul (victime, drum, risc pe zone), iar salvatorii montează popi și intră pe drumul primit.

| Verificare | Unde | Rezultat |
|---|---|---|
| 0.5 kg pe spate: coborâre, patru labe, ridicare, frecare 0.7–1.0 | MuJoCo | 40 din 40 |
| 0.5 kg, sub placa de 0.75 m | MuJoCo | 16 din 16 (și fără pachet 16 din 16) |
| respirație 22/min și 10/min | semnal simulat, câte 300 de încercări | găsită de fiecare dată |
| două victime, răspuns, prioritate, piese lăsate | robot cinematic, 13 porniri | 13 din 13, în 153–174 s |
| drumul salvatorilor | aceleași porniri | la cel puțin 0.74 m de robotul oprit |
| înălțimile din raport | aceleași porniri | 1.13 / 0.73 / 2.28 m (reale: 1.15 / 0.75 / 2.30 m) |
| scriptul întreg, cu robot simplificat în locul Isaac | de la start la salvatori lângă victime | 285 s, fără erori |

**Ce e simulat:** răspunsul victimei, mișcarea pieptului și măsurătorile de distanță vin din modele matematice, nu din senzori
reali. Vocile sunt sintetizate. Salvatorii sunt doar vizuali, fără fizică. Riscul e o estimare din geometrie, nu o expertiză.

**Adăugat la 1.01.2027:** raportul e un document A4 cu fotografii din camera robotului (una pe zonă, iar la fiecare sursă caldă
una color și una termică), jurnal și locuri pentru semnături, marcat „exercițiu – simulare”. Lanterna e pe casca robotului; capul
ei se înclină, ca să lumineze înainte și în patru labe. Doar desenată: masa ei nu e în fizică. Verificat cu același robot simplificat.

**Tot la 1.01.2027:** lumină moale sub plăci și în camere (doar pentru vizibilitate, reglabilă) și un detector de pericole cu trei
bare: metan, monoxid de carbon, radiații. Concentrațiile sunt inventate, pe încăperi, cu câte o sursă locală; senzorii au întârziere
și zgomot. Valorile intră în raport și în punctajul de risc al zonei. Pe camera robotului, un chenar galben încadrează sursa caldă
pe care o vede; mărimea vine din imaginea termică.

**În Isaac: netestat.** De urmărit: cât de luminos e interiorul, fereastra cu bare, chenarul de pe camera robotului, salvarea fotografiilor, lumina lanternei, mersul cu politica învățată și 0.5 kg pe spate, căderea pachetului, sunetul pe Windows,
fluiditatea.

## Politicile finale folosite în proiect

Toate sunt în `C:\dev\IsaacLab\logs\rsl_rl\`. Copia de siguranță e în `Documents\TRACE_backup\rsl_rl` (361 de fișiere, 1.67 GB, 4.12.2026).

| Mod | Experiment | Folder | Model |
|---|---|---|---|
| Mers + ghemuit (A9, v3) | `trace_g1_multimode` | `2026-12-13_20-43-12` | `model_5997.pt` |
| Ridicare (A11, v3) | `trace_g1_standup` | `2026-12-15_00-59-00` | `model_5997.pt` |
| Redresare în patru labe (A13, v7) | `trace_g1_crawl` | `2026-12-30_20-40-09` | `model_10994.pt` |

Coborârea în patru labe, mersul în patru labe și ridicarea din patru labe nu sunt politici: sunt traiectorii calculate
(`isaac/trace_isaac/quad_gait.py` și `quad_gait.npz`, A15).

Variante anterioare, păstrate pentru comparație:

- StandUp v1: `trace_g1_standup/2026-12-03_01-50-10`;
- StandUp v2: `trace_g1_standup/2026-12-03_19-07-12`;
- Crawl v1: `trace_g1_crawl/2026-12-03_22-20-20`;
- Crawl v2: `trace_g1_crawl/2026-12-04_18-27-20`;
- Crawl v3: `trace_g1_crawl/2026-12-04_21-24-20`;
- Crawl v4: `trace_g1_crawl/2026-12-05_02-34-21`;
- Crawl v5: `trace_g1_crawl/2026-12-14_18-06-29`;
- Crawl v6: `trace_g1_crawl/2026-12-30_18-53-14`;
- MultiMode v1: `trace_g1_multimode/2026-12-03_00-10-49`;
- MultiMode v2: `trace_g1_multimode/2026-12-04_23-01-05`.

Fiecare folder are și `exported/policy.onnx` și `policy.pt`, adică politica exportată pentru rulare fără Isaac Lab (sim-to-sim).

### M15. Ritm mai rapid

Scop: misiune mai scurtă, fără etape scoase. În simularea cinematică a misiunii (nu în Isaac), de la start până când
salvatorii ajung la victime: **285 s înainte, 180 s acum**.

| Ce | Înainte | Acum |
|---|---|---|
| Comanda de mers în curte / ghemuit | 0.6 / 0.35 m/s | 0.75 / 0.5 m/s (politica e antrenată până la 0.8) |
| Comanda de mers în camere, rotire | 0.4 m/s, 0.6–0.7 rad/s | 0.65 m/s, 0.9 rad/s |
| Patru labe: coborâre, pași, ridicare | ritm ×1 | ×1.3, ×1.3, ×1.15 |
| Respirația | 16 s, după dialog | 10 s, în timpul dialogului |
| Căutarea | și colțuri mici; se întorcea în camera 1 | doar unde încape un om (0.4 m²); termină camera 1 din drum |
| Salvatorii: mers / genunchi / târâș | 1.15 / 0.55 / 0.42 m/s | 1.6 / 0.8 / 0.6 m/s |

Patru labe, în MuJoCo, pe molozul și sub placa din scena misiunii, 100 de porniri (coborâre, trecere, ridicare):

| Ritm (coborâre, pași, ridicare) | Reușite | Durata |
|---|---|---|
| 1, 1, 1 | 94 | 29 s |
| **1.3, 1.3, 1.15** | **100** | 24 s |
| 1.4, 1.4, 1.15 | 99 | 22.5 s |
| 1.4, 1.4, 1.3 | 97 | 22 s |

Respirația în 10 s: găsită în 80 din 80 de încercări simulate, cu eroare de cel mult 1 respirație/min. Căutarea: 12 din 12
porniri corecte, 85–102 s.

Dacă placa video nu ține pasul, scriptul desenează 25 de cadre/s în loc de 50; la final scrie cât a durat în realitate o
secundă de misiune. `--ritm sigur` readuce vitezele robotului de dinainte.

**În Isaac:** misiunea funcționează cum trebuie, observat de operator la 1.01.2027 (M14 și M15 împreună), fără log salvat aici.

### M16. Salvatorii ajung mai repede și dau primul ajutor

- **Mai repede:** așteaptă lângă intrare, pornesc la 1 s după trimiterea raportului (nu după ce se termină replicile) și se
  mișcă cu 2.0 / 1.1 / 0.85 m/s (mers, genunchi, târâș). Sub placa joasă rămâne câte un singur om odată.
- **Primul ajutor** (`first_aid.py`, doar vizual): butelie și mască de oxigen, apoi folia termică derulată peste victimă.
  Folia e calculată pe forma corpului, ca o plasă care cade peste el. Victima conștientă mulțumește.
- **Robotul** se întoarce pe loc spre victimă; pe camera lui chenarul devine verde, „VICTIMA 2: PRELUATA”.
- **Tasta 4** mută camera principală pe primul salvator.

| De la raport, în simularea cinematică (nu în Isaac) | M15 | M16 |
|---|---|---|
| Ultimul salvator lângă victimă | 48 s | 30 s |
| Toate victimele preluate, cu prim ajutor | – | 35 s |
| Toată misiunea | 180 s | 166 s |

**În Isaac: netestat.** De urmărit: întoarcerea robotului pe loc după raport și cum arată folia.

### M17. Ridicarea după cădere, replica seismică, harta live, vocea, drona, rezultatul

**Ridicarea după cădere** (`getup.py`, fără antrenament). Înainte o făcea politica StandUp, care se zbătea. Acum sunt etape
calculate: stă o clipă, se rostogolește pe burtă, își aduce genunchii sub el, pune mâinile jos, apoi aceeași ridicare ca la ieșirea de
sub plăci. După fiecare etapă verifică unde a ajuns; dacă nu a reușit, reia. StandUp și Crawl rămân doar rezervă. La o
dezechilibrare mai mică (peste ~22°) se oprește 0.8 s, ca mersul să își recapete echilibrul.

Prima încercare, împins din brațe, a eșuat: 0 din 28 (brațele au 25 N·m). A mers ridicând trunchiul din șolduri, pe călcâie.

| Verificare în MuJoCo (căderi după un impuls, din orice direcție, nefolosite la optimizare) | În picioare |
|---|---|
| Model normal, frecare 0.6–1.0 | 32 / 32 |
| Frecare × 0.8 | 14 / 14 |
| Frecare × 1.25, rigiditate × 0.9 | 14 / 14 |
| Rigiditate × 1.15 | 14 / 14 |

Durata de la cădere până în picioare: 12–15 s, o dată 18 s (a reluat întoarcerea). Nu e testată între moloz.

**Restul:**

- **Replica seismică** (`aftershock.py`): vine o dată, în camera 2. Imaginea se zguduie, lumina pâlpâie, cad praf și tencuială. Doar
  vizual: plăcile și fizica nu se schimbă. Robotul se oprește, măsoară din nou tavanul, iar raportul crește riscul zonelor acoperite.
- **Harta live** (`web.py`): server local, 127.0.0.1. Refuză cererile venite de la alte site-uri.
- **Comenzi vocale** (`sar/mission/commands.py`): din browser, cu microfonul oprit implicit.
- **Drona** (`drone.py`): vizuală, înconjoară blocul cât robotul străbate curtea, deci nu lungește misiunea. Scanarea ei intră pe hartă.
- **Rezultatul** (`sar/mission/compare.py`): expunerea oamenilor cu și fără robot. Ipoteză: fără robot, un salvator ar face aceeași
  căutare, pe același drum și în același timp. Gazele și radiațiile sunt cele din simulare.

Replica adaugă ~6 s; o împingere cu tasta P adaugă ~15 s.

**În Isaac: netestat.** De urmărit: dacă împingerea (P) îl dărâmă, cum se ridică, drona la start și praful de la replică.

### M18. Drona ajută robotul; tasta R repetată oriunde

**Greșeală reparată.** Operatorul a apăsat `R` și Isaac s-a închis: în curte sau sub plăci, zona în care cade molozul ieșea
cu lungime negativă, iar scriptul se oprea cu eroare. Fusese verificată doar în camera 2. Acum merge oriunde, de mai multe ori,
iar o eroare într-un efect, în harta web sau la dronă oprește doar acel lucru, nu misiunea.

**Ce face drona pentru robot** (`drone.py`, măsurat cu raze prin scenă, cu zgomot de 1.5 cm):

| Ce vede drona | Ce face robotul cu informația |
|---|---|
| Loc lăsat în acoperiș: 1.3 m, la x = −5.25…−4.75 (fisura reală: −5.5…−4.5) | La o replică sau la „stop” nu rămâne sub el: iese întâi. Zona primește un punct de risc în raport |
| Acoperișul de deasupra robotului, înainte și după replică | Pornește după ce drona a măsurat din nou; valoarea intră în raport |
| Poziția robotului, apoi a salvatorilor | Stă deasupra lor, ca releu; pe hartă se vede legătura. Releul e doar desenat, radioul nu e simulat |

Robotul coboară în patru labe chiar în zona fisurii, deci tot petrece câteva secunde sub locul slab.

**În Isaac: netestat.** De urmărit: `R` în curte și drona peste acoperiș după secunda 14.

### M19. Obstacole reale pe jos, raport PDF, voci naturale

**Obstacole.** 13 corpuri rigide libere pe traseu: 10 cărămizi (25 × 12 × 6.5 cm, 3.5 kg) și 3 bucăți de beton (30 × 22 × 14 cm, 15 kg).
Înainte, harta robotului ignora tot ce era sub 13 cm, iar prin curte și pe sub plăci mergea drept pe axă.

| Pas | Cum |
|---|---|
| Vede | camera de adâncime, 2 cadre/s, zgomot 0.0038·r² (ca RealSense D435), obstacole între 3.5 și 60 cm, până la 3.5 m |
| Recunoaște | grupează celulele de 5 cm și decide din mărimea măsurată: cărămidă, bucată de beton sau moloz. Nu e rețea neuronală |
| Ocolește | programare dinamică pe următorii 3 m; 0.38 m de la mijlocul robotului în picioare, 0.45 m în patru labe |
| În camere | cărămizile scumpesc drumul pe harta de căutare, dar nu îl închid |

0.45 m vine din MuJoCo: în patru labe tălpile ies până la 0.30–0.32 m în lateral.

Verificare în afara Isaac, cu senzor simulat și mers simplificat (un punct care urmărește comanda, cu abateri):

| | Fără ocolire | Cu ocolire |
|---|---:|---:|
| Cărămizi peste care trece mijlocul robotului, misiune completă | 4 din 13 | 0 din 13 |
| Cea mai mică distanță talpă–cărămidă | 0 cm | 22 cm |
| Treceri la sub 20 cm de mijlocul robotului, 10 încercări noi × 8 obstacole | – | 0 din 80 |
| Durata misiunii | ~172 s (M17) | ~182 s |

Două greșeli găsite pe drum: tavanul plăcii joase ajungea pe hartă ca obstacol (trecea la 0 cm de cărămidă sub placă), iar în
curte drumul avea voie să se abată doar 1 m.

**Raport.** PDF A4 în `D:\rapoartetrace`, tipărit cu Edge pe alt fir; refăcut la final, cu comparația om–robot.

**Voci.** `voci_naturale.py` generează cele 42 de replici cu voci neurale. Verificat aici doar cu un serviciu fals (fără acces la
Microsoft din mediul de lucru): conversia, filtrul și numele fișierelor.

**În Isaac: netestat.** De urmărit: dacă politica de mers ține virajele mai dese, cărămizile mutate (rândul din consolă) și PDF-ul.

### M20. Șase sisteme de senzori și interfața web cu mai multe pagini

Forțele de contact, cuplurile și vitezele vin din fizica simulării. Zgomotul, derivele și parametrii senzorilor sunt modelate.

| Sistem | Cum funcționează | Ce schimbă la robot |
|---|---|---|
| Forță în tălpi | 4 celule pe talpă; centrul de presiune din echilibrul tălpii | talpa încărcată care se mișcă > 0.3 m/s timp de 0.1 s = alunecare: viteză × 0.7, 1.5 s |
| IMU + encodere | filtru Kalman extins, 6 stări (poziție, viteză, direcție, deriva giroscopului) | nimic: misiunea merge pe poziția din simulare, filtrul e doar comparat cu ea |
| Motoare și baterie | I = τ/(Kt·N), pierderi R·I², model termic cu două mase; baterie 54 V | anunță la 70 °C, reduce viteza de la 90 °C |
| Ultrasunete + cameră | ponderi 1/σ²; praful de după replică ascunde pixeli din camera de adâncime | viteză × 0.5 cât camera vede sub 25 % din pixeli |
| Accelerometru pe placă | în pachetul lăsat la prima victimă; alarmă STA/LTA la unda P; frecvența proprie prin FFT | se oprește înainte de zguduitura puternică |
| Lanț de gaz MQ-4 | Rs/R0 = 12·ppm^−0.36, divizor, filtru RC, ADC 12 biți, calibrare la 5000 ppm | valoarea calibrată e cea folosită pentru praguri |

Verificare în afara Isaac (modelele singure, apoi misiunea completă cu un robot simplificat și o alunecare provocată):

| Măsurătoare | Rezultat |
|---|---|
| Abaterea poziției după 40 m: filtru / doar encodere | ~0.2 m / ~3.2 m |
| Alarme false ale accelerometrului | 0 în 90 de minute |
| Avertizare înainte de zguduitură, 20 de încercări | 0.98–1.16 s |
| Frecvența proprie înainte / după replică (scăderea de 6 % e pusă în model) | 6.8 / 6.4 Hz |
| Gaz la 20 % LIE: eroare calibrat / necalibrat | sub 1 / peste 4 puncte procentuale |
| Durata misiunii | 184 s (182 s fără senzorii de la bord) |
| Senzorii de contact dispar în timpul misiunii | consola scrie „oprit”, misiunea continuă |

Greșeli găsite la test: frecvența „dinainte” se măsura după zguduitură (3.1 Hz, adică chiar cutremurul), iar vibrația de fond ieșea
mai mare decât cea declarată.

**Interfața web**: misiune, hartă 3D, starea robotului, senzori, imagini, victime și raport; temă luminoasă și întunecată. Fără biblioteci externe.
Serverul răspunde doar pe calculatorul local.

**În Isaac: netestat.** De urmărit: anunțurile false de alunecare (mersul real are impact la fiecare pas) și temperaturile motoarelor.

### M21. Mai puține obstacole, misiune mai scurtă

Robotul făcea ocoluri de până la 1.3 m în curte. Pe lângă cele 13 obstacole din M19, ocolea și sfărâmăturile mici din decor de pe traseu.

- Rămân 3 obstacole: o cărămidă și o bucată de beton în curte, o cărămidă în prima cameră.
- Sfărâmăturile din decor stau doar pe margini: la peste 1.1 m de axă până la camere, 2 m în prima cameră.
- Un obiect văzut întâi ca „moloz” e anunțat când se apropie și îl recunoaște.
- Alunecările dese încetinesc robotul cel mult o dată la 12 s.

| În afara Isaac, robot simplificat | M20 | M21 |
|---|---:|---:|
| Durata misiunii | 184 s | 169 s |
| Obstacole anunțate | peste 10 | 3 |
| Cărămizi atinse | 0 | 0 |

**În Isaac: netestat.**

### M22. Interfața web în stilul raportului oficial

- Antet cu numărul misiunii (același ca în raport), obiectivul, ora și legătura cu robotul.
- Situația misiunii începe cu patru indicatori: victime identificate, victime preluate, atmosfera lângă robot, riscul clădirii.
- Pagină nouă, „Jurnalul operațiunii”: fiecare eveniment are număr, oră și tip (alertă, atenție, victimă, informare); se filtrează și se descarcă în CSV.
- „Starea sistemelor”: șase sisteme, fiecare cu valoarea și limita lui.
- Rămân marcajul „EXERCIȚIU – SIMULARE” și mențiunea că nu este un sistem al IGSU. Nicio siglă oficială.

Verificat cu date dintr-o misiune rulată în afara Isaac, pe calculator și pe ecran de telefon.

### M23. Aspect de dispecerat și siglă proprie

Albastru foarte închis cu auriu, în stilul unei săli de dispecerat (reper: STS). Ecran de pornire cu sigla, până sosesc primele date. Tema întunecată e acum
cea implicită; cea luminoasă rămâne în meniu.

Sigla (`sigla.svg`, semnul mic `emblema.svg`, `docs/sigla_trace.png` pentru prezentare) e desenată pentru proiect: cască de robot, unde radio, plăci
căzute. Nu folosește stema STS, IGSU sau a României.

### M24. Mai aproape de realitate și mai rapid

**Replica mișcă podeaua.** Până acum se zguduia doar imaginea. Acum robotul și obiectele libere primesc accelerația podelei (vârf ~0.1 g, aproape 4 s), iar
IMU-ul o simte. La avertizare și cât ține zguduitura, robotul își îndoaie genunchii. Cărămizile nu alunecă la 0.1 g: frecarea le ține pe loc.
`--cutremur 2` dublează forța, `--cutremur 0` lasă doar efectul vizual.

Verificat în MuJoCo cu traiectoriile calculate (reușite din 5 sau 10 încercări):

| Accelerație | 0 | 0.8 m/s² | 1.2 m/s² | 1.6 m/s² | 2.0–2.2 m/s² |
|---|---:|---:|---:|---:|---:|
| Mers în patru labe | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 |
| Stat în picioare, fără pas de echilibru | 5/5 | 5/5 | 3/5 | 4/5 | 4/5 |

De aici vârful ales, 1.0 m/s². Politica de mers nu a fost antrenată cu zguduituri; dacă robotul cade, intră ridicarea calculată.

**Praful umple camera.** Ceață și particule care se ridică într-o secundă și se așază treptat, aceeași valoare pe care o folosesc senzorii. Se vede și prin
camera robotului. `--fara_praf` îl oprește.

**Legătura radio.** Fiecare placă dintre robot și centru slăbește semnalul (868 MHz, 7 dB pe placă). Pe semnal slab imaginile sar, iar comenzile se
retrimit, cu cel mult 1 s întârziere. Drona devine releu: în camera 2, −100 dBm direct și −62 dBm prin dronă. Apare în antet și la Senzori.

**Localizare proprie, opțională** (`--localizare proprie`): robotul merge după poziția calculată de el. Scanarea de acum se așază peste harta făcută din
cele dinainte și corectează filtrul. Drumul misiunii, refăcut în afara Isaac cu alte erori ale senzorilor:

| Eroarea encoderelor | Abatere finală fără pereți | Abatere finală cu pereți |
|---|---:|---:|
| 2 % | 0.50 m | 0.45 m |
| 2 % | 0.55 m | 0.24 m |
| 5 % | 1.30 m | 0.23 m |
| 5 % | 1.39 m | 0.21 m |

Abaterea cea mai mare pe drum rămâne 0.27–0.53 m. Într-o misiune completă, cu encodere deja bune, corecția nu a ajutat: 35 cm față de 31 cm. De aceea
varianta implicită folosește în continuare poziția din simulare.

**Optimizare**
- Camera de adâncime și cea termică: 28 ms → 7 ms pe scanare, cu aceleași distanțe.
- O singură citire de pe placa video la fiecare pas; se calculează doar observațiile rețelei active și nicio recompensă.
- Calculele grele ale unei scanări se împart pe mai mulți pași.
- Dacă misiunea merge cu peste 10 % mai lent decât timpul real, scade pe rând: 25 cadre/s, DLSS Performance, camera robotului la jumătate din cadre.
  `--calitate maxima` oprește ajustarea.
- La final se afișează cât durează un pas: cât Isaac și cât calculele misiunii.

Durata misiunii a rămas 169 s (173 s cu localizare proprie), în afara Isaac, cu robot simplificat. **În Isaac: netestat.**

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

### Comenzi folosite

```bash
uv run --extra isaacsim isaaclab train --rl_library rsl_rl --task TRACE-G1-MultiMode --headless physics=isaacsim_physx
uv run --extra isaacsim isaaclab play --rl_library rsl_rl --task TRACE-G1-MultiMode --checkpoint latest --num_envs 16 --viz kit physics=isaacsim_physx
```

Checkpoint-urile sunt în `C:\dev\IsaacLab\logs\rsl_rl\trace_g1_multimode\<data_ora>\model_*.pt`. Nu sunt urcate pe GitHub.

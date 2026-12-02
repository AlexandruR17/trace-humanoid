# Instalare Isaac Lab 3.0 + Isaac Sim 6.2 pe Windows (RTX 5080)

Sursa: documentația oficială Isaac Lab v3.0.0 (`docs/source/isaaclab/installation.rst`
și `quickstart.rst` din repository-ul isaac-sim/IsaacLab, tag `v3.0.0`).

Isaac Lab 3.0 folosește `uv`, care descarcă singur Python 3.12, PyTorch (CUDA 13)
și restul pachetelor. Nu ai nevoie de conda și nici de un venv creat manual.
Python-ul pe care îl ai deja instalat nu contează.

## 0. Verificări

- **Windows 11** (64 biți). Windows 10 nu mai apare ca platformă suportată.
- **Driver NVIDIA 580.88 sau mai nou.** Verifici în cmd:
  ```bat
  nvidia-smi
  ```
  Dacă e mai vechi, instalează ultimul driver din NVIDIA App sau de pe nvidia.com.
- **RAM:** pentru Isaac Sim se recomandă cel puțin 32 GB. VRAM: 16 GB (ai exact cât trebuie).
- **Spațiu pe disc:** câteva zeci de GB liberi pe partiția unde instalezi.

## 1. Activează căile lungi în Windows

PowerShell ca **Administrator** (Start → scrie „PowerShell” → click dreapta → Run as administrator):
```powershell
New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name LongPathsEnabled -Value 1 -PropertyType DWORD -Force
```

## 2. Instalează Git

Descarcă **Git for Windows** de pe git-scm.com și instalează-l cu opțiunile implicite.

## 3. Instalează uv

Deschide un **Command Prompt nou** (cmd, nu PowerShell):
```bat
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```
Închide cmd-ul, deschide unul nou și verifică:
```bat
uv --version
```

## 4. Descarcă Isaac Lab 3.0

```bat
mkdir C:\dev
cd C:\dev
git clone https://github.com/isaac-sim/IsaacLab.git --branch v3.0.0
cd IsaacLab
```

## 5. Primul test (fără Isaac Sim, rapid)

La prima rulare, `uv` descarcă Python 3.12, PyTorch și restul pachetelor (câțiva GB, durează):
```bat
uv run isaaclab train --rl_library rsl_rl --task Isaac-Cartpole-Direct --num_envs 16 --viz newton_gl physics=newton_mjwarp
```
Trebuie să se deschidă o fereastră cu cartpole-uri care învață. Închide fereastra sau apasă Ctrl+C.

## 6. Instalează și testează Isaac Sim 6.2

Proiectul nostru are nevoie de Isaac Sim (camere, segmentare, LiDAR, date sintetice):
```bat
uv run --extra isaacsim isaaclab train --rl_library rsl_rl --task Isaac-Cartpole-Direct --num_envs 16 --viz kit physics=isaacsim_physx
```
- Prima dată ți se cere să accepți **licența NVIDIA Omniverse (EULA)**: scrii `Yes`.
- Prima pornire poate dura **peste 10 minute** (descarcă extensii și compilează shader-e). E normal.

> ⚠️ **Important:** de acum înainte pune **mereu** `--extra isaacsim` în comenzile `uv run`.
> Fără el, `uv` poate sincroniza mediul fără Isaac Sim și îl reinstalează data viitoare.

## 7. Unitree G1

Lista mediilor (și ce motoare fizice suportă fiecare):
```bat
uv run --extra isaacsim isaaclab list_envs --show_presets
```

Antrenament G1 pe teren accidentat, fără vizualizare (cel mai rapid). Lasă-l să ruleze:
```bat
uv run --extra isaacsim isaaclab train --rl_library rsl_rl --task Isaac-Velocity-Rough-G1 physics=isaacsim_physx
```
Dacă rămâi fără memorie video, adaugă `--num_envs 2048`.

Vizualizezi politica antrenată:
```bat
uv run --extra isaacsim isaaclab play --rl_library rsl_rl --task Isaac-Velocity-Rough-G1 --checkpoint latest --num_envs 16 --viz kit physics=isaacsim_physx
```
Ca să vezi rapid cum arată, înainte să antrenezi tu ceva, încearcă `--checkpoint pretrained`
(merge doar dacă NVIDIA a publicat un model pentru acest mediu).

Graficele de antrenare (TensorBoard, apoi deschizi http://localhost:6006 în browser):
```bat
uv run --extra isaacsim python -m tensorboard.main --logdir logs/rsl_rl
```

Toate opțiunile unei comenzi:
```bat
uv run --extra isaacsim isaaclab train --help
```

## 8. VS Code

1. Instalează extensia **Python** (Microsoft).
2. File → Open Folder → `C:\dev\IsaacLab`.
3. În terminalul din VS Code:
   ```bat
   uv run --extra isaacsim isaaclab --editor
   ```
   Comanda generează `.vscode\settings.json` (autocompletare pentru Isaac Lab și Isaac Sim).
4. `Ctrl+Shift+P` → **Python: Select Interpreter** → `C:\dev\IsaacLab\.venv\Scripts\python.exe`.
5. Pentru terminal: `Ctrl+Shift+P` → **Terminal: Select Default Profile** → **Command Prompt**.

## 9. Proiectul nostru (modulele fără Isaac)

Dezarhivează `sar_humanoid.zip` în `C:\dev\sar_humanoid`, apoi în cmd:
```bat
cd C:\dev\sar_humanoid
pip install numpy matplotlib pytest
python -m pytest -q
python scripts\demo_offline.py
```

## Probleme frecvente

| Problemă | Soluție |
|---|---|
| `uv` nu e recunoscut | Deschide un cmd **nou** după instalare |
| Erori cu căi prea lungi / fișiere lipsă la clonare | Pasul 1, apoi șterge `C:\dev\IsaacLab` și clonează din nou |
| Eroare de driver / CUDA | Driver ≥ 580.88 (`nvidia-smi`) |
| Isaac Sim pare blocat la prima pornire | Așteaptă 10–15 minute; prima dată descarcă și compilează |
| Out of memory (VRAM) | `--num_envs 2048` sau `1024` |
| Fereastra Kit e foarte lentă | Antrenează fără `--viz`; vizualizezi doar la `play` |

Dacă apare o eroare, copiază **tot** textul din consolă (ultimele ~30 de rânduri) și trimite-l.

# Sursele sunetelor

**Vocile** sunt sintetizate (nu sunt înregistrări ale unor persoane reale):

| Fișiere | Model | Licență |
|---|---|---|
| `r_*` (robotul, inclusiv alertele `r_gaz`, `r_co`, `r_rad`), `c_*` (răspunsurile la comenzi), `s_*` (salvatorii) | Piper `ro_RO-mihai-medium` | setul de date: CC0 |
| `v_ajutor`, `v_multumesc` (victima 1) | Coqui VITS `ro/cv`, de Neon.ai | BSD-3-Clause |

**Celelalte** sunt înregistrări reale de pe Freesound, luate din setul [ESC-50](https://github.com/karolpiczak/ESC-50)
(K. J. Piczak, 2015; setul în ansamblu: CC BY-NC 3.0). Au fost tăiate, amestecate și aduse la 22 kHz mono.

| Fișier | Original | Autor | Licența înregistrării |
|---|---|---|---|
| `bataie_2`, `bataie_3` | [Wood_Knocks_2](https://www.freesound.org/people/RutgerMuller/sounds/103999/) | RutgerMuller | CC0 |
| `respiratie` | [female deep breathing](https://www.freesound.org/people/Walter_Odington/sounds/18631/) | Walter_Odington | CC0 |
| `pas` | [wooden panel footstep 3](https://www.freesound.org/people/Yoyodaman234/sounds/223162/) | Yoyodaman234 | CC0 |
| `pasi_salvatori` | [footsteps_down_stairs_1](https://www.freesound.org/people/sinatra314/sounds/209471/) | sinatra314 | CC BY |
| `vant` | [20080322.wind.medium](https://www.freesound.org/people/dobroide/sounds/51036/) | dobroide | CC BY |
| `sirena` | [550AT 3x1M](https://www.freesound.org/people/djscrizzle/sounds/72688/) | djscrizzle | CC BY |
| `trosnet_1` | [Grince Plac Lg Lo 2](https://www.freesound.org/people/beskhu/sounds/70366/) | beskhu | CC BY |
| `trosnet_2` | [Creaking Floorboard](https://www.freesound.org/people/Benboncan/sounds/101381/) | Benboncan | CC BY |
| `zavor` | [Mouse](https://www.freesound.org/people/CGEffex/sounds/97793/) | CGEffex | CC BY |

`bip`, `folie` (foșnetul foliei termice), `drona` și `replica` (vuietul replicii seismice) sunt generate.

Textele tuturor replicilor sunt în `replici.json`. Vocile generate cu `scripts/voci_naturale.py` rămân doar pe PC-ul pe care a fost rulat.

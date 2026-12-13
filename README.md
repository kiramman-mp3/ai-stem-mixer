# 🎧 AI Stem-Mixer

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Demucs](https://img.shields.io/badge/Demucs-htdemucs-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://github.com/facebookresearch/demucs)
[![SQLite](https://img.shields.io/badge/SQLite-3-003B57?style=flat-square&logo=sqlite&logoColor=white)](https://www.sqlite.org/)
[![Pedalboard](https://img.shields.io/badge/Pedalboard-DSP-1DB954?style=flat-square)](https://github.com/spotify/pedalboard)
[![Tkinter](https://img.shields.io/badge/GUI-Tkinter-2563EB?style=flat-square)](https://docs.python.org/3/library/tkinter.html)

**AI Stem-Mixer** es un sistema local de DJ automático en Python basado en separación de fuentes (*stems*), análisis armónico mediante la Rueda de Camelot y renderizado de transiciones profesionales sin depender de APIs de streaming con DRM. Está pensado para entusiastas de la música, desarrolladores de audio DSP y DJs que desean generar y previsualizar sets continuos desde su biblioteca local (`MP3`, `FLAC`, `WAV`).

El proyecto se construyó de forma modular en dos fases —preprocesamiento offline con redes neuronales y motor de mezcla/reproducción de baja latencia— combinando una interfaz de línea de comandos (`CLI`) con una consola gráfica de estudio (`GUI`).

> [!TIP]
> Forma más rápida de arrancarlo en local:
> ```powershell
> pip install -r requirements.txt
> python -m src.main gui
> ```

---

## 📖 Descripción

### ¿Qué problema resuelve?
Unir canciones locales con un *crossfade* simple provoca choques de graves, voces superpuestas, desfases de ritmo y saltos bruscos de tonalidad o volumen. AI Stem-Mixer automatiza el análisis musical, la separación en cuatro pistas independientes (`vocals`, `drums`, `bass`, `other`) y la ejecución de mezclas por frases y *Hot Cues* respetando reglas de cabina profesional.

### ¿Qué hace?
1. Escanea recursivamente una carpeta local de música (`MP3`, `FLAC`, `WAV`) y calcula el hash `SHA-256` de cada archivo para evitar reprocesamientos.
2. Extrae BPM normalizado (`70-165 BPM`), rejilla de beats y compases, límites estructurales de frase, energía RMS, tonalidad Camelot y presencia vocal, guardando todo en `data/library.db`.
3. Separa cada pista en 4 stems normalizados conjuntamente usando `demucs` (`htdemucs`, en `CUDA`, `MPS` o `CPU`) y los cachea por hash en `data/stems_cache/`.
4. Ordena la playlist mediante un grafo ponderado (vecino más cercano multi-inicio + refinamiento `2-opt`) que prioriza compatibilidad Camelot, continuidad de BPM (incluyendo relaciones *half/double-time*) y curva de energía.
5. Renderiza el set en streaming (solo 2 pistas en RAM a la vez) usando el audio original para los cuerpos y los stems calibrados únicamente en las ventanas de cruce, con *time-stretching* Rubber Band, rampa gradual de tempo, bloqueo de fase de bombos y limitador maestro transparente.
6. Permite escuchar el set en vivo con `sounddevice` (Play/Pause, seek instantáneo en el waveform, control de volumen, previsualización de cruces individuales y monitor de la red neuronal).

### ¿Para quién está pensado?
Para usuarios con bibliotecas locales de música en `MP3`, `FLAC` o `WAV`, estudiantes e ingenieros de procesamiento digital de señales (DSP) y creadores que quieran experimentar con mezclas automáticas por stems 100% offline.

---

## ✨ Características

* **Análisis musical offline y persistente**: detecta BPM, *beatgrid*, *downbeats*, límites de frase de 8 compases, energía RMS y código Camelot (`1A`-`12B`) con perfiles Krumhansl-Schmuckler en `SQLite`.
* **Separación de stems con caché por hash**: ejecuta `htdemucs` en lote con normalización conjunta para preservar el balance original y omite pistas ya procesadas.
* **Secuenciación armónica por grafo**: construye el orden óptimo minimizando saltos de BPM, disonancias en la Rueda de Camelot y cambios bruscos en la curva de energía (`1-10`).
* **Cinco estrategias de transición por stems**: selecciona y ejecuta `bass_swap`, `acapella_out`, `stem_swap`, `filter_sweep` o `drum_roll_cut`, aplicando *Hot Cues* en momentos destacados, filtros Butterworth continuos sin clics (`scipy.signal.sosfilt`), *ducking* vocal reactivo y excepción armónica.
* **Calidad de estudio y bajo consumo de RAM**: calibra las ganancias de los stems contra el archivo original (`fit_stem_gains` cacheado en `SQLite`), reproduce el maestro original en los cuerpos y escribe el archivo final en streaming procesando solo 2 pistas simultáneamente.
* **Consola gráfica DJ en Tkinter**: muestra portadas embebidas (`FLAC`/`MP3`) en doble deck, waveform interactivo con bloques de transición resaltados, `Play/Pause`, control de volumen, reordenamiento manual de playlist, override de estrategia y previsualización rápida de un cruce.
* **Ventana dedicada de monitoreo neuronal**: visualiza en tiempo real la arquitectura `htdemucs`, gráficos de uso de `CPU`, `RAM` y `GPU` (`VRAM`) y medidores VU reales por stem.

---

## 🛠️ Tecnologías Utilizadas

* **Interfaz gráfica y visualización**: `tkinter`, `ttk`, `Pillow`
* **Audio DSP y análisis musical**: `librosa`, `scipy`, `numpy`, `soundfile`, `pedalboard`, `pyrubberband`
* **Separación de fuentes (ML)**: `demucs` (`htdemucs`), `torch`, `torchaudio`
* **Reproducción en tiempo real y telemetría**: `sounddevice`, `psutil`
* **Persistencia y CLI**: `sqlite3`, `argparse`
* **Pruebas y calidad de código**: `unittest`, `flake8`

---

## 🏗️ Arquitectura

```mermaid
graph TD
    A["Carpeta Local (MP3/FLAC/WAV)"] --> B["analyzer.py (DSP + Camelot + Frases)"]
    B --> C[("SQLite data/library.db")]
    C --> D["separator.py (Demucs htdemucs)"]
    D --> E["Caché data/stems_cache/<hash>/"]
    C --> F["sequencer.py (Grafo Camelot + BPM + Energía)"]
    E --> G["mixer.py (Streaming + Hot Cues + 5 Estrategias)"]
    F --> G
    G --> H["Master WAV/FLAC"]
    H --> I["player.py (sounddevice Streaming)"]
    I --> J["gui.py + nn_monitor.py (Decks, Waveform y Monitor NN)"]
    G --> K["main.py (CLI)"]
```

La arquitectura separa el cómputo pesado en una fase offline (`analyzer.py` y `separator.py`) que persiste metadatos y stems en disco, de una fase ágil de secuenciación, mezcla en streaming y reproducción (`sequencer.py`, `mixer.py`, `player.py` y `gui.py`).

---

## 📁 Estructura del Proyecto

```bash
DJ/
├── .flake8                  # Configuración de estilo (max-line-length = 100)
├── .gitignore               # Exclusión de cachés, entornos virtuales y audios
├── requirements.txt         # Dependencias de Python
├── README.md                # Documentación del proyecto
├── src/
│   ├── __init__.py          # Versión del paquete
│   ├── config.py            # Rutas, constantes DSP y parámetros de Demucs
│   ├── db.py                # Esquema SQLite, migraciones y capa de acceso
│   ├── analyzer.py          # Módulo 1: ingesta, BPM, Camelot, intro/outro y frases
│   ├── separator.py         # Módulo 2: separación Demucs y normalización conjunta
│   ├── sequencer.py         # Módulo 3: secuenciación por grafo Camelot/BPM/energía
│   ├── mixer.py             # Módulo 4: motor DJ en streaming, Hot Cues y 5 cruces
│   ├── dj_brain.py          # Red neuronal DeepDJTransitionNet (10.1M params, PyTorch)
│   ├── main.py              # Módulo 5: CLI (scan, build-mix, status, gui)
│   ├── player.py            # Reproductor streaming sounddevice (Play/Pause/Seek/Vol)
│   ├── artwork.py           # Extractor de portadas FLAC/MP3 y vinilo fallback
│   ├── gui.py               # Interfaz gráfica de estudio DJ con waveform
│   └── nn_monitor.py        # Ventana dedicada con gráficos de red neuronal y VU
└── tests/
    ├── test_analyzer.py     # Pruebas unitarias de análisis DSP y Camelot
    ├── test_artwork.py      # Pruebas de extracción de portadas y fallback
    ├── test_db.py           # Pruebas de persistencia SQLite y caché de ganancias
    ├── test_dj_brain.py     # Pruebas de arquitectura, gradientes y verificación IA
    ├── test_gui.py          # Pruebas de helpers de GUI, timeline y VU reales
    ├── test_main.py         # Pruebas de subcomandos CLI
    ├── test_mixer.py        # Pruebas DSP, 5 estrategias y render end-to-end
    ├── test_player.py       # Pruebas de streaming, seek, volumen y waveform
    ├── test_separator.py    # Pruebas de separación, caché y normalización conjunta
    └── test_sequencer.py    # Pruebas de Camelot, BPM y curva de energía
```

---

## 💻 Requisitos del Sistema

* **Python**: `3.10+` (probado en `Python 3.13.17` sobre Windows).
* **Hardware**: CPU multinúcleo (GPU NVIDIA con `CUDA` o Apple Silicon `MPS` recomendadas para acelerar `htdemucs`).
* **Dependencias de sistema opcionales**: `ffmpeg` en el `PATH` si se decodifican archivos `MP3` complejos con `demucs`; `rubberband` CLI es opcional ya que `pedalboard.time_stretch` integra Rubber Band nativamente.

---

## 🚀 Instalación y Configuración

1. Clona el repositorio y entra en la carpeta del proyecto:
   ```powershell
   git clone <url-del-repositorio>
   cd DJ
   ```

2. Crea y activa un entorno virtual:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. Instala las dependencias:
   ```powershell
   pip install -r requirements.txt
   ```

4. No se requieren variables de entorno ni claves API; el sistema opera 100% en local. Los archivos generados en `data/` (`library.db` y `stems_cache/`) están excluidos en `.gitignore`.

---

## ▶️ Uso y Ejecución

### Interfaz Gráfica (Estudio DJ)
```powershell
python -m src.main gui
```
Desde la ventana puedes seleccionar tu carpeta de música, ejecutar `Analizar + Stems`, reordenar la playlist (`▲ Subir` / `▼ Bajar`), forzar una estrategia de cruce, usar `Probar Cruce (~2s)` para escuchar una transición puntual, reproducir el set completo con el waveform interactivo y abrir `Gráficos Red Neuronal`.

### Línea de Comandos (CLI)

| Comando | Descripción |
| :--- | :--- |
| `python -m src.main scan <carpeta>` | Escanea la carpeta, guarda metadatos en `SQLite` y separa los 4 stems con `htdemucs`. |
| `python -m src.main scan <carpeta> --skip-stems` | Solo analiza metadatos musicales sin ejecutar Demucs. |
| `python -m src.main status` | Muestra la tabla de pistas indexadas, BPM, Camelot y estado de stems cacheados. |
| `python -m src.main build-mix <salida.wav>` | Secuencia la playlist y exporta el set maestro en `.wav` o `.flac`. |
| `python -m src.main gui` | Abre la interfaz gráfica completa. |
| `python -m unittest discover -s tests -v` | Ejecuta la suite completa de 43 pruebas unitarias y de integración. |
| `flake8 src tests` | Verifica el cumplimiento de estilo PEP 8 (`max-line-length = 100`). |

---

## 🎛️ Reglas DSP y Estrategias de Mezcla

### Catálogo de transiciones soportadas

| Estrategia | Condición de activación | Comportamiento por stems |
| :--- | :--- | :--- |
| `bass_swap` | Pistas compatibles en BPM (`±6%`) como mezcla principal. | Barrido paso-bajo en Track A, paso-alto progresivo en Track B e intercambio de `bass` sin solapar dos bajos. |
| `acapella_out` | Track A con voz dominante (`>= 34%`) y Track B con entrada más instrumental (`<= 28%`). | Mantiene la voz de A con eco sincronizado al BPM y *ducking* reactivo sobre melodía y voz de B. |
| `stem_swap` | Ambas pistas con alta carga vocal (`>= 32%`) sin repetirse consecutivamente. | Cruce `equal-power` en baterías/melodías, intercambio limpio de graves al centro y separación de voces. |
| `filter_sweep` | Subida marcada de energía hacia Track B (`rms_b > 1.12 * rms_a`). | Barrido paso-alto (`40 -> 1400 Hz`) sobre Track A mientras B entra sin graves hasta el golpe del *drop*. |
| `drum_roll_cut` | Salto de BPM superior al `±6%` o cambio brusco de género. | Echo-out limpio sincronizado al BPM (`3/4` de tiempo) con cola húmeda cayendo sobre el golpe 1 de B. |

### Persistencia en SQLite (`src/db.py`)

| Tabla | Propósito |
| :--- | :--- |
| `tracks` | Metadatos musicales, `file_hash` único, `beat_grid_json`, `downbeat_grid_json`, `phrase_boundaries_json`, `camelot_code` e intervalos Intro/Outro. |
| `stems_cache` | Rutas a `vocals.wav`, `drums.wav`, `bass.wav`, `other.wav`, modelo utilizado y caché `stem_gains_json` para restaurar el balance original. |

---

## 🗺️ Roadmap de Funcionalidades

- [x] Módulo 1: ingesta, extracción de BPM, rejilla de beats, frases y tonalidad Camelot (`src/analyzer.py`).
- [x] Módulo 2: separación por lotes con Demucs `htdemucs`, caché por hash y normalización conjunta (`src/separator.py`).
- [x] Módulo 3: secuenciación óptima por grafo Camelot, BPM *half/double-time* y curva de energía (`src/sequencer.py`).
- [x] Módulo 4: motor DJ en streaming con 5 estrategias, Hot Cues, rampa de tempo y limitador transparente (`src/mixer.py`).
- [x] Módulo 5: interfaz CLI y exportación maestra `.wav`/`.flac` (`src/main.py`).
- [x] Interfaz gráfica de estudio con portadas, waveform interactivo, reproductor `sounddevice`, preview rápido y monitor de red neuronal (`src/gui.py`, `src/player.py`, `src/nn_monitor.py`).
- [ ] Exportación de cues en formato Rekordbox/Serato XML.
- [ ] Capturas de pantalla en `docs/capturas/`.

---

## 🤝 Contribuidores

| Contribuidor | Commits |
| :--- | :---: |
| Johan Rodríguez | 54 |

---

## ✍️ Autor

Johan Rodríguez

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
2. Extrae el BPM exacto (ajustado a la rejilla de beats y normalizado a `70-165 BPM`), rejilla de beats y compases, límites estructurales de frase, energía RMS, tonalidad Camelot y presencia vocal, guardando todo en `data/library.db`.
3. Separa cada pista en 4 stems normalizados conjuntamente usando `demucs` (`htdemucs`, en `CUDA`, `MPS`, GPU Intel con OpenVINO o `CPU`) y los cachea por hash en `data/stems_cache/`.
4. Ordena la playlist mediante un grafo ponderado (vecino más cercano multi-inicio + refinamiento `2-opt`) que prioriza compatibilidad Camelot, continuidad de BPM (incluyendo relaciones *half/double-time*) y curva de energía.
5. Renderiza el set en streaming (solo 2 pistas en RAM a la vez) usando el audio original para los cuerpos y los stems calibrados únicamente en las ventanas de cruce, con transiciones de 16 compases por defecto, *time-stretching* Rubber Band, rampa gradual de tempo, bloqueo de fase de bombos y limitador maestro transparente.
6. Mide cada transición (pico, carga del limitador, salto de volumen, choque de graves y desfase de baterías) y avisa de las que no cumplen los umbrales.
7. Permite escuchar el set en vivo con `sounddevice` (Play/Pause, seek instantáneo en el waveform, control de volumen, previsualización de cruces individuales y monitor de la red neuronal).

### ¿Para quién está pensado?
Para usuarios con bibliotecas locales de música en `MP3`, `FLAC` o `WAV`, estudiantes e ingenieros de procesamiento digital de señales (DSP) y creadores que quieran experimentar con mezclas automáticas por stems 100% offline.

---

## 📸 Capturas

| | |
| :---: | :---: |
| <img width="420" src="docs/capturas/estudio-principal.png" alt="Ventana principal"> | <img width="420" src="docs/capturas/monitor-red-neuronal.png" alt="Monitor de redes neuronales"> |
| <sub>Estudio principal: decks, waveform con las transiciones resaltadas, playlist secuenciada y registro con el desfase medido de cada cruce.</sub> | <sub>Monitor: arquitectura de Demucs, sugerencia de `DeepDJTransitionNet`, uso de CPU/RAM/GPU y VU por stem.</sub> |

Capturas generadas con una biblioteca sintética de ejemplo (`Demo Artist`, `Sample Band`), sin datos reales.

---

## ✨ Características

* **Análisis musical offline y persistente**: detecta BPM exacto (regresión sobre la rejilla de beats en lugar del tempo cuantizado de `librosa`), *beatgrid*, *downbeats*, límites de frase de 8 compases, energía RMS y código Camelot (`1A`-`12B`) con perfiles Krumhansl-Schmuckler en `SQLite`.
* **Separación de stems con caché por hash**: ejecuta `htdemucs` en lote con normalización conjunta para preservar el balance original y omite pistas ya procesadas.
* **Aceleración en GPU Intel con OpenVINO**: en equipos sin NVIDIA, `openvino-gpu` ejecuta la red de Demucs en la GPU integrada (Intel Arc) y deja el STFT en la CPU, porque OpenVINO no admite números complejos. En un Core Ultra 9 285H separa 40 s de audio en 2,4 s frente a 31,6 s en CPU, con stems equivalentes (43-56 dB de SNR frente a PyTorch). Se elige sola con `auto` si hay GPU Intel.
* **Secuenciación armónica por grafo**: construye el orden óptimo minimizando saltos de BPM, disonancias en la Rueda de Camelot y cambios bruscos en la curva de energía (`1-10`).
* **Beatmatching medido sobre el audio**: dentro de cada ventana de cruce se busca el factor de tempo (±0,8 %) y la fase (±medio beat) que alinean los bombos de A y B, y se estira con el motor R2 de Rubber Band, que respeta la temporización. Se usan los bombos y no todos los golpes porque hi-hats y cajas siguen patrones distintos en cada género (dembow, trap) y engañan a la correlación. Seis de ocho pares difíciles de la biblioteca de prueba quedan por debajo de 20 ms a 16 compases.
* **Cinco estrategias de transición por stems**: unas reglas explícitas, iguales en la CLI y en la GUI, seleccionan y ejecutan `bass_swap`, `acapella_out`, `stem_swap`, `filter_sweep` o `drum_roll_cut`, aplicando *Hot Cues* en momentos destacados, filtros Butterworth continuos sin clics (`scipy.signal.sosfilt`), *ducking* vocal reactivo y excepción armónica.
* **Transiciones de longitud configurable**: 4, 8, 16 o 32 compases (`--transition-bars` o el selector de la GUI); por defecto 16, con el intercambio de bajo en el golpe del compás 17.
* **Métricas objetivas de calidad**: cada transición se mide sobre el audio real y los avisos se muestran en la CLI, en la GUI y opcionalmente en un informe JSON (`--quality-report`).
* **Calidad de estudio y bajo consumo de RAM**: calibra las ganancias de los stems contra el archivo original (`fit_stem_gains` cacheado en `SQLite`), reproduce el maestro original en los cuerpos y escribe el archivo final en streaming procesando solo 2 pistas simultáneamente.
* **Consola gráfica DJ en Tkinter**: muestra portadas embebidas (`FLAC`/`MP3`) en doble deck, waveform interactivo con bloques de transición resaltados, `Play/Pause`, control de volumen, reordenamiento manual de playlist, override de estrategia y previsualización rápida de un cruce.
* **Ventana dedicada de monitoreo neuronal**: visualiza en tiempo real la arquitectura `htdemucs`, gráficos de uso de `CPU`, `RAM` y `GPU` (`VRAM`), medidores VU reales por stem y la sugerencia de `DeepDJTransitionNet`.
* **Red entrenada con transiciones reales**: `train-brain` (o el botón `Entrenar DeepDJNet`) renderiza las cuatro estrategias largas en pares de tu biblioteca, las puntúa y ajusta la red; solo puede decidir si gana a las reglas en pares que no vio.
* **Exportación a Rekordbox**: BPM, rejilla, tonalidad, cuatro Hot Cues (intro, mix in, mix out, outro) y la playlist ordenada en un XML importable.
* **Exportación a Serato sin tocar la biblioteca**: copia las canciones `FLAC`/`MP3` a una carpeta nueva, numeradas en el orden del set, y escribe solo en las copias los Hot Cues y la rejilla en el formato de etiquetas de Serato.
* **Limpieza de archivos regenerables**: las previsualizaciones de la GUI van a una carpeta temporal que se vacía al cerrar, y `clean` borra las antiguas y los stems huérfanos.

---

## 🛠️ Tecnologías Utilizadas

* **Interfaz gráfica y visualización**: `tkinter`, `ttk`, `Pillow`
* **Aceleración**: `openvino` (GPU Intel Arc o CPU) para la red de Demucs
* **Audio DSP y análisis musical**: `librosa`, `scipy`, `numpy`, `soundfile`, `pedalboard`, `pyrubberband`, `mutagen` (etiquetas de Serato)
* **Separación de fuentes (ML)**: `demucs` (`htdemucs`), `torch`, `torchaudio`
* **Reproducción en tiempo real y telemetría**: `sounddevice`, `psutil`
* **Persistencia y CLI**: `sqlite3`, `argparse`
* **Pruebas y calidad de código**: `unittest` (compatible con `pytest`), `flake8`

---

## 🏗️ Arquitectura

```mermaid
graph TD
    A["Carpeta Local (MP3/FLAC/WAV)"] --> B["analyzer.py (DSP + Camelot + Frases)"]
    B --> C[("SQLite data/library.db")]
    C --> D["separator.py (Demucs htdemucs)"]
    D --> E["Caché data/stems_cache/<hash>/"]
    C --> F["sequencer.py (Grafo Camelot + BPM + Energía)"]
    E --> G["mixer.py (StemMixer en streaming)"]
    F --> G
    T["transitions.py (Reglas + 5 Estrategias)"] --> G
    U["cues.py (Hot Cues + Fase)"] --> G
    V["dsp.py (Tempo, Filtros, Limitador)"] --> T
    G --> Q["quality.py (Métricas por transición)"]
    N["dj_brain.py (Sugerencia, no altera el audio)"] -.-> G
    G --> H["Master WAV/FLAC"]
    H --> I["player.py (sounddevice Streaming)"]
    I --> J["gui.py + gui_layout.py + nn_monitor.py"]
    G --> K["main.py (CLI)"]
```

La arquitectura separa el cómputo pesado en una fase offline (`analyzer.py` y `separator.py`) que persiste metadatos y stems en disco, de una fase ágil de secuenciación, mezcla en streaming y reproducción. Las reglas de `transitions.py` deciden cada cruce; la red de `dj_brain.py` solo deja su sugerencia en el registro (línea discontinua).

---

## 📁 Estructura del Proyecto

```bash
DJ/
├── .flake8                  # Configuración de estilo (max-line-length = 100)
├── .gitignore               # Exclusión de cachés, entornos virtuales y audios
├── requirements.txt         # Dependencias de Python
├── requirements-dev.txt     # Dependencias de desarrollo (flake8, pytest)
├── README.md                # Documentación del proyecto
├── roadmap.md               # Pendientes detallados y su motivo
├── docs/capturas/           # Capturas de la GUI con biblioteca sintética
├── src/
│   ├── __init__.py          # Versión del paquete
│   ├── config.py            # Rutas, constantes DSP y parámetros de Demucs
│   ├── db.py                # Esquema SQLite, migraciones y capa de acceso
│   ├── analyzer.py          # Módulo 1: ingesta, BPM, Camelot, intro/outro y frases
│   ├── separator.py         # Módulo 2: separación Demucs y normalización conjunta
│   ├── openvino_demucs.py   # Red de Demucs en OpenVINO (GPU Intel) con STFT en CPU
│   ├── sequencer.py         # Módulo 3: secuenciación por grafo Camelot/BPM/energía
│   ├── mixer.py             # Módulo 4: StemMixer, render en streaming y bus master
│   ├── transitions.py       # Reglas de elección y render de las 5 estrategias
│   ├── cues.py              # Hot Cues de entrada/salida y alineación de fase
│   ├── dsp.py               # Time-stretch, filtros, fades, eco y limitador
│   ├── quality.py           # Métricas objetivas de cada transición
│   ├── dj_brain.py          # DeepDJTransitionNet (PyTorch) y su validación
│   ├── brain_training.py    # Entrenamiento con transiciones reales medidas
│   ├── rekordbox.py         # Exportación a Rekordbox XML
│   ├── serato.py            # Copias con cues y rejilla en etiquetas de Serato
│   ├── housekeeping.py      # Previsualizaciones temporales y limpieza
│   ├── main.py              # Módulo 5: CLI (scan, build-mix, train-brain, export-rekordbox...)
│   ├── player.py            # Reproductor streaming sounddevice (Play/Pause/Seek/Vol)
│   ├── artwork.py           # Extractor de portadas FLAC/MP3 y vinilo fallback
│   ├── gui.py               # Interfaz gráfica: estado, eventos, render y reproducción
│   ├── gui_layout.py        # Construcción de los widgets de la ventana
│   ├── gui_helpers.py       # Helpers sin Tkinter (timeline, VU, plan)
│   ├── gui_theme.py         # Paleta de colores
│   └── nn_monitor.py        # Ventana dedicada con gráficos de red neuronal y VU
└── tests/
    ├── test_analyzer.py     # Pruebas unitarias de análisis DSP y Camelot
    ├── test_artwork.py      # Pruebas de extracción de portadas y fallback
    ├── test_db.py           # Pruebas de persistencia SQLite y caché de ganancias
    ├── test_brain_training.py # Pruebas del entrenamiento con datos reales y su validación
    ├── test_dj_brain.py     # Pruebas de arquitectura, gradientes y verificación IA
    ├── test_gui.py          # Pruebas de helpers de GUI, timeline y VU reales
    ├── test_housekeeping.py # Pruebas de limpieza y del comando clean
    ├── test_main.py         # Pruebas de subcomandos CLI
    ├── test_mixer.py        # Pruebas DSP, 5 estrategias y render end-to-end
    ├── test_quality.py      # Pruebas de métricas de calidad
    ├── test_rekordbox.py    # Pruebas de la exportación a Rekordbox XML
    ├── test_serato.py       # Pruebas del formato Serato y de que los originales no cambian
    ├── test_player.py       # Pruebas de streaming, seek, volumen y waveform
    ├── test_openvino_demucs.py # Pruebas de que el modelo partido y OpenVINO igualan a PyTorch
    ├── test_separator.py    # Pruebas de separación, caché y normalización conjunta
    └── test_sequencer.py    # Pruebas de Camelot, BPM y curva de energía
```

---

## 💻 Requisitos del Sistema

* **Python**: `3.10+` (probado en `Python 3.13.17` sobre Windows).
* **Hardware**: CPU multinúcleo. Para acelerar `htdemucs`: GPU NVIDIA con `CUDA`, Apple Silicon con `MPS` o GPU Intel (Arc o integrada de Core Ultra) con `openvino-gpu`. La NPU Intel AI Boost se probó y no se usa: no es más rápida que la CPU y hoy produce stems incorrectos.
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

3. Instala las dependencias (añade `requirements-dev.txt` si vas a ejecutar pruebas o el linter):
   ```powershell
   pip install -r requirements.txt
   pip install -r requirements-dev.txt
   ```

4. No se requieren variables de entorno ni claves API; el sistema opera 100% en local. Los archivos generados en `data/` (`library.db` y `stems_cache/`) están excluidos en `.gitignore`.

5. Si analizaste tu biblioteca con una versión anterior, corrige los BPM guardados (no vuelve a analizar el audio):
   ```powershell
   python -m src.main refine-bpm
   ```

---

## ▶️ Uso y Ejecución

### Interfaz Gráfica (Estudio DJ)
```powershell
python -m src.main gui
```
Desde la ventana puedes seleccionar tu carpeta de música, ejecutar `Analizar + Stems`, reordenar la playlist (`▲ Subir` / `▼ Bajar`), forzar una estrategia de cruce, elegir los compases de las transiciones, usar `Probar Cruce (~2s)` para escuchar una transición puntual, reproducir el set completo con el waveform interactivo y abrir `Gráficos Red Neuronal`.

### Línea de Comandos (CLI)

| Comando | Descripción |
| :--- | :--- |
| `python -m src.main scan <carpeta>` | Escanea la carpeta, guarda metadatos en `SQLite` y separa los 4 stems con `htdemucs`. |
| `python -m src.main scan <carpeta> --skip-stems` | Solo analiza metadatos musicales sin ejecutar Demucs. |
| `python -m src.main scan <carpeta> --device openvino-gpu` | Separa los stems en la GPU Intel con OpenVINO (la primera vez convierte la red y la guarda en `data/openvino/`). |
| `python -m src.main status` | Muestra la tabla de pistas indexadas, BPM, Camelot y estado de stems cacheados. |
| `python -m src.main build-mix <salida.wav>` | Secuencia la playlist, exporta el set maestro en `.wav` o `.flac` e imprime las métricas de cada transición. |
| `python -m src.main build-mix <salida.wav> --transition-bars 8` | Usa transiciones de 8 compases (`4`, `8`, `16` o `32`; por defecto `16`). |
| `python -m src.main build-mix <salida.wav> --quality-report calidad.json` | Guarda además las métricas en JSON para comparar versiones del motor. |
| `python -m src.main set-bpm "All About That Bass" 134` | Vuelve a analizar una pista partiendo del BPM indicado, para corregir errores de proporción 3:2 o 2:1; conserva sus stems. |
| `python -m src.main refine-bpm` | Recalcula el BPM exacto de las pistas ya analizadas a partir de su rejilla de beats. |
| `python -m src.main build-mix <salida.wav> --brain-decides` | Deja elegir la estrategia a la red, solo si `train-brain` la validó; si no, deciden las reglas. |
| `python -m src.main train-brain --pairs 40` | Mide 40 pares reales, valida la red con validación cruzada y la guarda (`data/dj_brain.pt` y `data/dj_brain.json`). |
| `python -m src.main export-rekordbox rekordbox.xml` | Exporta la biblioteca y la playlist ordenada a Rekordbox XML. |
| `python -m src.main export-serato <carpeta>` | Copia las canciones a `<carpeta>` en el orden del set y etiqueta las copias para Serato; los originales no se modifican. |
| `python -m src.main clean --dry-run` | Lista previsualizaciones y stems huérfanos que se pueden borrar; sin `--dry-run` los borra. |
| `python -m src.main gui` | Abre la interfaz gráfica completa. |
| `python -m unittest discover -s tests -v` | Ejecuta la suite completa de 86 pruebas unitarias y de integración (también con `pytest`). |
| `flake8 src tests` | Verifica el cumplimiento de estilo PEP 8 (`max-line-length = 100`). |

---

## 🎛️ Reglas DSP y Estrategias de Mezcla

### Catálogo de transiciones soportadas

| Estrategia | Condición de activación | Comportamiento por stems |
| :--- | :--- | :--- |
| `bass_swap` | Pistas compatibles en BPM (`±6%`) como mezcla principal. | Barrido paso-bajo en Track A, paso-alto progresivo en Track B durante toda la ventana e intercambio de `bass` en el golpe del compás N+1 (el 17 con 16 compases), sin solapar dos bajos. |
| `acapella_out` | Track A con voz dominante (`>= 34%`) y Track B con entrada más instrumental (`<= 28%`). | Mantiene la voz de A con eco sincronizado al BPM y *ducking* reactivo sobre melodía y voz de B. |
| `stem_swap` | Ambas pistas con alta carga vocal (`>= 32%`) sin repetirse consecutivamente. | Cruce `equal-power` en baterías/melodías, intercambio limpio de graves al centro y separación de voces. |
| `filter_sweep` | Subida marcada de energía hacia Track B (`rms_b > 1.12 * rms_a`). | Barrido paso-alto (`40 -> 1400 Hz`) sobre Track A mientras B entra sin graves hasta el golpe del *drop*. |
| `drum_roll_cut` | Salto de BPM superior al `±6%`. Se aplica siempre en ese caso, aunque se haya forzado otra estrategia, para no solapar pistas desfasadas. | Corta melodía, voz y bajo de A en el primer beat (con cola de eco), deja un loop de un compás de su batería durante 4 compases con redoble de corcheas en el último, y B entra de golpe. |

### Calidad de las transiciones (`src/quality.py`)

Cada transición se mide sobre el audio antes del limitador y frente a los cuerpos de A y B que la rodean. Si supera un umbral, se emite un aviso.

| Métrica | Qué mide | Aviso si |
| :--- | :--- | :--- |
| `peak_dbfs` | Pico de la transición antes del limitador. | `> 0 dBFS` |
| `limited_ratio` | Fracción de muestras que el limitador tuvo que comprimir. | `> 1%` |
| `loudness_jump_db` | Mayor diferencia de RMS con los cuerpos de A y B. | `> 3 dB` |
| `bass_excess_db` | Graves (`< 150 Hz`) de la transición frente a los cuerpos; un valor alto indica dos bajos a la vez. | `> 3 dB` |
| `beat_offset_ms` | Desfase entre los bombos de A y B en el solape (correlación de ataques por debajo de 150 Hz). | `> 20 ms` |

### DeepDJTransitionNet (`src/dj_brain.py`)

La red se entrena con transiciones reales: `train-brain` renderiza `bass_swap`, `stem_swap`, `acapella_out` y `filter_sweep` en pares de la biblioteca, puntúa cada render con las métricas de calidad y ajusta la cabeza de estrategia. Con validación cruzada se compara la estrategia que elige la red con la que eligen las reglas en pares que no vio; solo si la red gana se marca como validada en `data/dj_brain.json`, y solo entonces `--brain-decides` (o la casilla `La red decide` de la GUI) le deja elegir. Mientras tanto es asesora: su sugerencia aparece en el monitor y en el registro, pero no cambia el audio.

Con 40 pares de la biblioteca de prueba la red puntúa 0,439, las reglas 0,438 y la mejor elección posible 0,497, así que hoy no está validada (ver `roadmap.md`).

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
- [x] Reglas únicas para elegir transiciones en CLI y GUI, con la red neuronal como sugerencia.
- [x] Transiciones configurables (16 compases por defecto) y corte seco cuando el tempo no se puede cuadrar.
- [x] BPM exacto a partir de la rejilla de beats y comando `refine-bpm`.
- [x] Métricas objetivas de calidad por transición e informe JSON.
- [x] Beatmatching corregido con el audio (deriva y fase medidas en la ventana) y time-stretch sin deriva.
- [x] `drum_roll_cut` con loop de batería de 4 compases y redoble, como describe la guía original.
- [x] Entrenamiento de `DeepDJTransitionNet` con transiciones reales y validación antes de dejarla decidir.
- [ ] Que la red supere a las reglas en validación cruzada (hoy empata: 0,439 frente a 0,438).
- [x] Fase alineada por bombos en pares con ritmos muy distintos (de 176 a 24 ms en el peor caso medido).
- [x] Corrección manual de BPM con `set-bpm` (errores de proporción 3:2 o 2:1).
- [x] Separación de stems acelerada en GPU Intel con OpenVINO.
- [ ] Separación en la NPU Intel AI Boost (hoy compila pero devuelve stems con ~34 % de error y no es más rápida que la CPU).
- [ ] Detectar automáticamente esos errores de BPM durante el análisis.
- [x] Exportación de cues y playlist a Rekordbox XML.
- [x] Capturas de pantalla en `docs/capturas/`.
- [x] Exportación a Serato en copias etiquetadas, sin modificar los originales.

---

## 🤝 Contribuidores

| Contribuidor | Commits |
| :--- | :---: |
| Johan Rodríguez | 110 |

---

## ✍️ Autor

Johan Rodríguez

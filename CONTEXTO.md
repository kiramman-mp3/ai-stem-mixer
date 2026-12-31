# Contexto del proyecto

## Qué es

AI Stem-Mixer es un DJ automático local: analiza una carpeta de música (MP3/FLAC/WAV), separa cada canción en voz, batería, bajo y resto con Demucs, ordena el set por tonalidad Camelot, BPM y energía, y renderiza un WAV/FLAC continuo con transiciones hechas a partir de los stems. Se usa por CLI o por una GUI Tkinter guiada. Es un proyecto personal y de portafolio.

## Stack

- Python 3.10+ (probado con 3.13 en Windows 11). Sin `pyproject`: dependencias en `requirements.txt` con versiones mínimas (`>=`).
- Audio: `numpy`, `scipy`, `librosa`, `soundfile`, `pedalboard` (time-stretch R2, filtros, eco), `pyrubberband` (alternativa).
- Separación: `demucs` (`htdemucs`, `htdemucs_ft`) sobre `torch`; `openvino` opcional para GPU Intel, en `requirements-intel.txt`.
- Red propia: `DeepDJTransitionNet` en PyTorch (~9,7 M parámetros).
- Persistencia: SQLite (`data/library.db`) y stems WAV en `data/stems_cache/<sha256>/`.
- GUI: Tkinter, `pillow`, `sounddevice`, `psutil`. Etiquetas Serato con `mutagen`.
- Pruebas: `unittest`/`pytest` y `flake8`.

## Arquitectura

```
scan:      archivo -> analyzer (BPM, rejilla, inicio de compás, Camelot, intro/outro, frases) -> db.tracks
           -> separator (Demucs, normalización conjunta) -> stems_cache + db.stems_cache
build-mix: db -> sequencer (matriz de costes, vecino más cercano + 2-opt vectorizado) -> plan
           -> mixer.StemMixer (2 pistas en RAM a la vez):
              cues (Hot Cue in/out, fase por bombos) -> transitions (regla o red) -> dsp
              -> quality (métricas por transición) -> limitador -> WAV/FLAC
exports:   db + plan -> rekordbox.py (XML) / serato.py (copias etiquetadas)
train:     brain_training mide las 4 estrategias largas por par y ajusta solo la capa final
```

La GUI (`gui.py`) lanza las tareas largas en hilos y recibe eventos por una `queue` que lee `_poll_ui_loop` cada 100 ms. El reproductor (`player.py`) tiene un hilo lector por archivo que llena un búfer de ~1 s; el callback de audio solo copia memoria y nunca lee del disco. Los hilos nunca tocan Tk: los ajustes se leen antes de lanzarlos (`_mixer_factory`) y el monitor de IA encola sus mensajes y los muestra en su `_tick`. Entrenar la red marca la app como ocupada.

## Estructura

```
src/config.py           rutas y constantes (BPM, compases, modelos)
src/db.py               esquema SQLite, migraciones por ALTER TABLE, upserts
src/analyzer.py         ingesta, hash SHA-256, BPM refinado, Camelot, intro/outro
src/key_detection.py    perfiles de tonalidad (krumhansl, temperley, edma), Camelot, MIREX
src/separator.py        Demucs, elección de dispositivo, caché de stems
src/openvino_demucs.py  red de HTDemucs en OpenVINO con STFT en CPU
src/sequencer.py        costes Camelot/BPM/energía y orden del set
src/mixer.py            StemMixer: render en streaming, preview, evaluate_strategies
src/transitions.py      reglas de estrategia y render de las 5 transiciones
src/cues.py             puntos de entrada/salida y refine_beatmatch
src/dsp.py              time-stretch, filtros progresivos, fades, eco, limitador
src/quality.py          métricas v3 (pico, salto en bordes, bajón, graves, desfase)
src/dj_brain.py         DeepDJTransitionNet, preentreno sintético, predicción
src/brain_training.py   entrenamiento con pares reales y validación sin las canciones de cada par
src/rekordbox.py        export a Rekordbox XML
src/serato.py           copias con Serato Markers2/BeatGrid
src/housekeeping.py     previsualizaciones temporales y comando clean
src/main.py             CLI (argparse)
src/gui*.py, nn_monitor.py, player.py, artwork.py, settings.py   interfaz
tests/                  una suite por módulo (170 pruebas)
scripts/measure_library.py  mide las 4 estrategias en pares fijos de la biblioteca (JSON antes/después)
scripts/fetch_giantsteps.py descarga GiantSteps+ (CC BY-SA 4.0) en data/giantsteps/
scripts/evaluate_keys.py    compara métodos de tonalidad (MIREX) con GiantSteps o un CSV
.github/workflows/ci.yml    CI: flake8 y pytest en Ubuntu con torch CPU (la GUI se salta sin pantalla)
MASTER_PROMPT.md        especificación original del proyecto
roadmap.md              pendientes y resultados medidos
```

## Comandos

```
pip install -r requirements-dev.txt
pip install -r requirements-intel.txt   # opcional: OpenVINO para GPU Intel
python -m src.main scan <carpeta> [--device openvino-gpu]
python -m src.main build-mix salida.wav [--transition-bars 16]
python -m src.main upgrade-analysis   # actualiza pistas con un análisis anterior
python -m src.main set-key "<pista>" "B minor"   # tonalidad manual; --auto la devuelve al análisis
python -m src.main gui
python -m pytest          # 170 pruebas, ~1 min
python -m flake8 src tests scripts
python -m scripts.measure_library data/medicion.json [--compare data/antes.json]
python -m scripts.fetch_giantsteps && python -m scripts.evaluate_keys --giantsteps data/giantsteps
```

No hay build: es una aplicación de escritorio que se ejecuta con Python.

## Convenciones y decisiones

- Las pistas se identifican por SHA-256 del archivo; los stems se cachean por ese hash.
- `ANALYSIS_VERSION` (en `config.py`, ahora 3) se guarda en cada pista. `scan` y `upgrade-analysis` actualizan las antiguas con `upgrade_track`, que conserva BPM, rejilla de beats y energía (pueden venir de `set-bpm`) y recalcula compases, intro/outro y frases; si la pista es anterior a la 3 y su tonalidad es automática, también la tonalidad. La versión entra en la clave de la caché de entrenamiento y en la validación de la red.
- Inicio de compás (`estimate_downbeat_phase`): de los 4 desfases posibles gana el de más ataques de bombo (<150 Hz) y cambios de armonía en sus beats; si el desfase 0 queda a menos de `DOWNBEAT_MIN_MARGIN` del mejor, se mantiene el 0. Limitaciones: asume compás de 4 beats sin beats perdidos y no detecta trap a doble tempo (compás de 8 beats). Rekordbox (`Battito=1`) y Serato se anclan en `first_downbeat_sec`.
- Tonalidad: perfil `edma` (`KEY_PROFILE`) votando en tramos de 15 s sobre el chroma CQT de la parte armónica (HPSS); cada tramo pesa por su número de tramas (`chroma_cqt` normaliza cada trama). MIREX como `mir_eval` (quinta solo hacia arriba). Medido con `scripts/evaluate_keys.py`: en GiantSteps+ (476 pistas) 0,682 MIREX y 63 % exactas, frente a 0,621 y 56 % de krumhansl sobre la mezcla entera. Límite: GiantSteps+ es EDM y `edma` se diseñó para EDM; la referencia de la biblioteca es pequeña. En la referencia de la biblioteca (`data/key_reference.csv`, 9 canciones con dos fuentes web coincidentes) acierta 8 de 9 frente a 7. `key_source` = `manual` (de `set-key`) no se recalcula nunca; `set-key --auto` lo devuelve a automático y baja `analysis_version` a 1 para que el siguiente `upgrade-analysis` lo reestime.
- Si un archivo cambia de contenido en la misma ruta, su fila conserva el id, adopta el hash nuevo y pierde el registro de stems para volver a separarse (`DatabaseManager._reconcile_changed_path`).
- Los cuerpos de cada canción se reproducen desde el audio original; los stems solo se usan en la ventana de transición.
- Si el tempo difiere más de un 6 %, siempre se usa `drum_roll_cut` (4 compases), aunque se haya forzado otra estrategia.
- Time-stretch con el motor R2 de Rubber Band (`high_quality=False`), porque R3 desplaza el contenido y desfasa las baterías.
- Los parámetros de la red (punto de swap, ducking, filtro) solo se aplican si la red está validada, `brain_decides` está activo, la estrategia la eligió la red (no un override ni el respaldo de las reglas) y además `params_validated`: en `train-brain` cada par se renderiza también con esos parámetros y deben ganar a los de por defecto en la estrategia que elige la red, en al menos 10 pares. No se ajustan con pares reales (vienen del preentrenamiento), por eso esa comparación no necesita validación cruzada.
- `dj_brain.json` guarda `weights_sha256`: el informe solo valida los pesos con que se hizo. Si otro proceso reentrena o cambian los pesos en memoria, la red deja de contar como validada.
- Si no hay ningún motor de time-stretch que conserve el tono (`pedalboard` o `pyrubberband` + `rubberband`), el render falla con `TimeStretchUnavailableError` y un mensaje claro. No se remuestrea, porque eso cambia el tono.
- Nivel del cruce: voces y `other` se funden con curvas de potencia constante (cos/sin), el ducking de B por la voz de A se normaliza con el pico de toda la mezcla de A (una voz floja apenas atenúa) y `transitions.ride_crossfade_level` sube como mucho `MAX_LEVEL_RIDE_DB` (3 dB) los compases que quedan por debajo de `cos²·A + sin²·B` (A y B solos). Nunca baja el nivel, para no tapar un choque de bajos. No sube lo que está por debajo de −60 dBFS (colas, fugas de Demucs) ni un compás cuyo pico pasaría del techo del limitador, y vuelve a ganancia 1 en los extremos para empalmar con los cuerpos. `level_dip_db` usa el mismo ideal, así que tras la compensación solo avisa de bajones de más de 3 dB que no se pudieron corregir. Con stems de ruido de igual nivel, cada compás queda a ±0,1 dB (antes, hasta −4 dB en el centro).
- Métricas v3 (`QUALITY_METRICS_VERSION` = 3): `edge_jump_db` y `level_dip_db` sustituyen a `loudness_jump_db`, que mezclaba el render con el contenido (un break en la ventana); queda como `mean_level_diff_db`, informativa.
- Bus master: limitador de picos con anticipación de 5 ms y release de 30 dB/s (`dsp.limit_peaks`), techo `MASTER_CEILING_DB` = −1 dBFS. El release continúa entre segmentos y los micro-empalmes de 15 ms son lineales: una media ponderada no puede superar el techo.
- `QUALITY_METRICS_VERSION` (en `quality.py`) entra en la clave de la caché de entrenamiento y en la validación de la red: si cambia una métrica, hay que volver a ejecutar `train-brain`. La clave de caché (`brain_training.pair_key`) incluye también la versión de análisis, el Camelot y el BPM de cada pista, porque `set-key` y `set-bpm` los cambian sin tocar el hash. `train-brain` (CLI y GUI) se niega a entrenar si alguna pista con stems tiene un análisis anterior, y `status` avisa de esas pistas; el informe de `--quality-report` lleva `quality_metrics_version`.
- Secuenciador: 2-opt con la matriz completa de mejoras en numpy (sumas prefijas en ambos sentidos, porque el coste no es simétrico). ~0,3 s con 100 pistas y ~20 s con 300; la GUI lo calcula en su hilo principal, válido mientras la biblioteca no pase de unas 200 pistas.
- `clean` solo borra carpetas con nombre SHA-256 que contengan únicamente WAV de stems (`housekeeping.is_stem_folder`), para no tocar nada ajeno si `--cache-dir` apunta mal.
- La red solo decide si `train-brain` la valida contra las reglas en pares no vistos; si no, solo sugiere. La validación deja fuera las canciones de cada par: para cada A -> B se entrena con los pares que no tienen ni A ni B (con pares al azar, A -> C en el entrenamiento delataba A -> B). Hacen falta al menos 10 pares evaluados así. No hay `--folds`.
- OpenVINO: la NPU se probó y se descartó (lenta e imprecisa).
- Textos de código, comentarios y CLI en español.

## Estado

- Versión `1.0.2.0` (archivo `VERSION`, que también lee `src/__init__.py`). La etiqueta `v1.0.0` es anterior a la regla de cuatro números.
- 1.0.1.0: re-etiquetar archivos sin error, limitador con anticipación, secuenciador rápido, `clean` seguro, GUI y reproductor sin tocar Tk ni el disco desde hilos o el callback, error claro sin time-stretch, numeración de Serato según el set, parámetros de la red con validación propia y validación sin las canciones de cada par.
- 1.0.2.0: CI en GitHub Actions y OpenVINO opcional; inicio de compás estimado (análisis v2, `upgrade-analysis`) y refine de beatmatch con saltos de beat entero; tonalidad con `edma` por tramos sobre HPSS (análisis v3) y `set-key`; métricas v3 (`edge_jump_db`, `level_dip_db`) y nivel del cruce estable (fades de potencia constante, ducking relativo y compensación de hasta +3 dB).
- Medición de 30 pares (métricas v3, antes y después del nivel): bajón medio dentro del cruce 3,64 → 0,66 dB, puntuación de las reglas 0,278 → 0,375 y de la mejor estrategia 0,371 → 0,439. Las métricas v3 invalidan la validación de la red: hay que volver a ejecutar `train-brain`.
- Funciona de punta a punta por CLI y GUI; pruebas y linter en verde.
- Problemas conocidos:
  - Los tests de GUI (`test_gui_app.py`) fallan de forma intermitente en Windows (~1 de cada 15 ejecuciones con 3 tests; más con más tests): Tcl a veces no lee `init.tcl` al crear otra instancia de `Tk()` en el mismo proceso. Ya pasaba antes de 1.0.1.0; repetir la ejecución. Conviene no añadir más tests que creen ventanas `Tk()` nuevas.
  - El salto de volumen de `stem_swap` venía de los fades lineales y del ducking; resuelto en 1.0.2.0. Los saltos que quedan en los bordes dependen del contenido de la ventana (un break de A o de B).
  - En la medición, Sia - Cheap Thrills (90 BPM) → Meghan Trainor - All About That Bass (134 BPM) se mezcla en largo con 225 ms de desfase de baterías: la proporción 3:2 no se trata como incompatible. Queda por investigar.
  - La alineación de compases (análisis v2) solo se ha medido con métricas; falta comprobarla escuchando.
- Medición real (2026-12-31, 107 pares, 35 canciones, métricas v2): con pares al azar la red ganaba (0,476 frente a 0,456); sin las canciones de cada par pierde (0,450 frente a 0,456) y no queda validada. Los parámetros de la red mejoran `bass_swap` (+0,064) pero en las elecciones de la red solo ganan por 0,005: no se usan. El `dj_brain.json` antiguo no tiene `weights_sha256`, así que ya no cuenta como validado.
- Pendientes del roadmap: comprobar las copias en Serato DJ e instalador sin Python.

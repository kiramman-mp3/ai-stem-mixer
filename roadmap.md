# Roadmap

Pendientes del proyecto, ordenados por impacto en el sonido. Cada punto dice por qué hace falta, cómo se comprueba que quedó resuelto y, si ya se hizo, qué se midió.

## 1. Beatmatching corregido con el audio — hecho

**Por qué.** Desde que el BPM se calcula sobre la rejilla de beats (`refine_bpm_from_beats`), el error de tempo bajó de ~2 % a ~0,1-0,4 %, pero en una transición de 16 compases ese resto todavía se nota. Medido con `quality.py` sobre la biblioteca local (diciembre de 2026):

| Par | 4 compases | 16 compases |
| :--- | :---: | :---: |
| `Bad Bunny - EoO` → `The Living Tombstone - Five Nights at Freddy's` | 15 ms | 58 ms (deriva de ~10 ms por compás) |
| `The Living Tombstone - Five Nights at Freddy's` → `LA OBSESIÓN - Mameleee` | 3 ms | 26 ms |
| `Jay Wheeler - Fuga` → `Bad Bunny - EoO` | 242 ms | 254 ms (desfase de fase constante) |

**Qué hacer.** Dentro de la ventana de cruce, medir con la correlación de bombos de `quality.py` el desfase al principio y al final, corregir el `stretch_rate` con la deriva y desplazar la entrada de B con la fase. Buscar con remuestreo lineal (barato, con la misma temporización) y aplicar Rubber Band solo al resultado final. Quedarse con la corrección únicamente si mejora el desfase medido.

**Hecho cuando.** `beat_offset_ms` queda por debajo de 20 ms en las transiciones de 16 compases de la biblioteca de prueba.

**Resultado.** `refine_beatmatch` (`src/cues.py`) busca a la vez el factor de tempo (±0,8 %, pasos de 0,05 %) y la fase (±medio beat). Al medir apareció una segunda causa: el motor R3 de Rubber Band (`high_quality=True`) adelanta los beats un ~0,16 %; con R2 la temporización es exacta y el render es ~2,5 veces más rápido. Los tres pares de la tabla quedan en 2, 1 y 3 ms a 16 compases.

**Segunda parte: fase por bombos.** En pares con ritmos muy distintos (por ejemplo `Trueno - PUMAS` → `Bad Bunny - BOKeTE`) la correlación de todos los ataques alineaba hi-hats y cajas de patrones diferentes y dejaba los bombos a ~176 ms. Se probó a estimar tempo y fase con las rejillas de beats del analizador, pero librosa a veces engancha los contratiempos y estropeaba pares que ya estaban bien (de 3 a 267 ms), así que se descartó. Lo que funcionó fue correlacionar solo los bombos (ataques por debajo de 150 Hz), tanto en la búsqueda como en la métrica:

| Par (16 compases) | Antes | Con bombos |
| :--- | :---: | :---: |
| `Trueno - PUMAS` → `Bad Bunny - BOKeTE` | 176 ms | 24 ms |
| `Rauw Alejandro - Macacoa 2000` → `Kendrick Lamar - Not Like Us` | 296 ms | 12 ms |
| `Rauw Alejandro - Macacoa 2000` → `Bad Bunny - EoO` | 292 ms | 11 ms |
| `Bad Bunny - EoO` → `The Living Tombstone - Five Nights at Freddy's` | 1 ms | 1 ms |
| `The Living Tombstone - Five Nights at Freddy's` → `LA OBSESIÓN - Mameleee` | 3 ms | 3 ms |
| `Jay Wheeler - Fuga` → `Bad Bunny - EoO` | 2 ms | 14 ms |

**Queda.** `Meghan Trainor - All About That Bass` → `Arcangel - Yoshi` sigue en ~225 ms, pero no por la fase: el analizador guardó la primera a 89,6 BPM y la canción va a ~134 (proporción 3:2), así que ningún estiramiento pequeño la cuadra. Se añadió `set-bpm <pista> <bpm>`, que vuelve a analizar la pista dando a librosa ese tempo como punto de partida: con 134 encuentra 134,07 BPM y una rejilla de 416 beats (antes 276). Queda detectar estos errores automáticamente durante el análisis.

## 2. `drum_roll_cut` con loop de batería — hecho

**Por qué.** La guía original (`MASTER_PROMPT.md`) pide cortar melodía y bajo de A, dejar un loop de 4 compases de `drums` y lanzar el estribillo de B. Hoy es un echo-out de 2 compases.

**Hecho cuando.** La estrategia deja sonar 4 compases de batería de A en loop antes del golpe de B, sin clics en los empalmes del loop.

**Resultado.** `build_drum_loop` (`src/transitions.py`) repite el primer compás de la batería de A y cierra con un redoble (dos negras y cuatro corcheas), con fundidos de 128 muestras en cada empalme. Melodía, voz y bajo de A se cortan en el primer beat con una cola de eco. Dos renders reales sin avisos de calidad.

## 3. Entrenar `DeepDJTransitionNet` con datos reales — hecho, sin validar todavía

**Por qué.** La red se entrena con ejemplos sintéticos etiquetados por las mismas reglas que eligen las transiciones, así que solo puede imitarlas y por eso es asesora.

**Qué hacer.** Renderizar varias estrategias por par de canciones de la biblioteca, puntuarlas con `quality.py` (y, si se quiere, con valoraciones propias) y entrenar con esa puntuación como objetivo.

**Hecho cuando.** En pares que no ha visto, la estrategia que elige la red obtiene de media menos avisos de calidad que la que eligen las reglas. Solo entonces tiene sentido dejar que decida.

**Resultado.** `train-brain` (`src/brain_training.py`) renderiza las cuatro estrategias largas en cada par, las puntúa con `TransitionQuality.score` y ajusta la cabeza de estrategia de la red. Con 40 pares de la biblioteca y validación cruzada de 5 particiones, la red obtiene 0,439 de puntuación media, las reglas 0,438 y el máximo posible (elegir siempre la mejor) 0,497. La red no gana con margen, así que queda marcada como no validada y `--brain-decides` sigue dejando decidir a las reglas.

**Segundo intento.** Tras alinear la fase por bombos (punto 1) y corregir el BPM de una pista con `set-bpm`, se repitió con 107 pares: la red obtiene 0,504, las reglas 0,480 y el máximo posible 0,556. La red gana en pares que no vio, así que queda validada y `--brain-decides` (o la casilla de Ajustes) ya le deja elegir.

**Tercera medición (1.0.1.0).** Esa validación repartía los pares al azar, así que la red ya había oído las canciones de cada par de prueba en otros pares (A -> C en el entrenamiento, A -> B en la prueba). Ahora cada par se juzga con una red entrenada sin ningún par que contenga sus canciones. Con 107 pares y las métricas v2 (limitador con techo de −1 dBFS), la validación antigua aún daba ventaja a la red (0,476 frente a 0,456), pero la nueva no: 0,450 frente a 0,456, con un máximo posible de 0,513. La ventaja era memoria de las canciones, así que la red queda sin validar y deciden las reglas. Sus parámetros mejoran `bass_swap` (+0,064), pero en las estrategias que ella elegiría solo ganan por 0,005 y tampoco se usan.

**Queda.** Con una sola biblioteca de 35 canciones la red no generaliza a canciones nuevas. Conviene repetir el entrenamiento con otras bibliotecas y añadir valoraciones de oído además de las métricas.

## 4. Otros

- Exportación a Rekordbox XML — hecho (`export-rekordbox`): BPM, rejilla, tonalidad, cuatro Hot Cues y la playlist ordenada.
- Exportación a Serato — hecho (`export-serato <carpeta>`). Serato no importa XML: guarda cues y rejillas en etiquetas binarias dentro de cada archivo. Para no tocar la biblioteca, se copian las canciones a una carpeta nueva, numeradas en el orden del set, y solo se etiquetan las copias (`Serato Markers2` y `Serato BeatGrid`, formato documentado por el proyecto `serato-tags`). Falta comprobarlo abriendo las copias en Serato DJ.
- Capturas de pantalla en `docs/capturas/` — hecho, con una biblioteca sintética.
- Aceleración de Demucs en hardware Intel — hecho para la GPU (`openvino-gpu`): la red corre en OpenVINO y el STFT/ISTFT, que usan números complejos, en la CPU. Medido en un Core Ultra 9 285H con 40 s de audio: 31,6 s en CPU con PyTorch, 2,4 s en la Arc 140T, con stems equivalentes (SNR 43-56 dB).
- NPU (Intel AI Boost) — descartada por ahora. Con el mismo modelo partido compila en ~3,5 minutos, tarda 1,8 s por segmento (igual que la CPU) y devuelve stems con un ~34 % de error relativo, probablemente por la precisión fp16 de alguna capa. Solo merece la pena si una versión futura del compilador de la NPU lo resuelve y además es más rápida.

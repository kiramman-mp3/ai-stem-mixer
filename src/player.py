"""Motor de reproducción de baja latencia por streaming con `sounddevice` y `soundfile`."""

from __future__ import annotations

import logging
import threading
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


def compute_waveform_peaks(audio_path: Path | str, num_bins: int = 360) -> list[float]:
    """Calcula la envolvente de picos [0.0, 1.0] por bloques sin cargar todo en RAM."""
    import soundfile as sf

    path = Path(audio_path)
    if not path.is_file() or num_bins <= 0:
        return []

    with sf.SoundFile(str(path), mode="r") as fh:
        total_frames = len(fh)
        if total_frames <= 0:
            return []
        frames_per_bin = max(1, total_frames // num_bins)
        peaks: list[float] = []
        for _ in range(num_bins):
            chunk = fh.read(frames_per_bin, dtype="float32", always_2d=True)
            if len(chunk) == 0:
                break
            peak = float(np.max(np.abs(chunk)))
            peaks.append(min(1.0, peak))

    max_p = max(peaks) if peaks else 0.0
    if max_p > 1e-6:
        peaks = [round(p / max_p, 4) for p in peaks]
    return peaks


@dataclass(eq=False)
class _Session:
    """Un archivo abierto y su hilo lector. El lector es el dueño del archivo."""

    fh: Any
    stop: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None


class RealtimeAudioPlayer:
    """Reproductor estéreo por streaming con Play/Pause, Seek instantáneo y Volumen.

    El callback de audio no lee del disco: un hilo lector llena un búfer en
    memoria (~`buffer_sec` por delante) y el callback solo copia de él, con un
    lock (`_cond`) que se mantiene microsegundos. Así un disco lento o la GUI no
    provocan cortes.

    Cada archivo cargado es una `_Session`: su lector es el único que lo lee y lo
    cierra al terminar, aunque `close()` deje de esperarlo. Un lector cuya sesión
    ya no es la actual no toca el estado compartido. `seek` solo fija la nueva
    posición, vacía el búfer y sube `_generation` para descartar lecturas en
    curso. `load`, `close` y la creación del stream se serializan con
    `_lifecycle`, que ni el callback ni el lector usan.
    """

    def __init__(self, blocksize: int = 2048, buffer_sec: float = 1.0) -> None:
        self._blocksize = blocksize
        self._buffer_sec = buffer_sec
        self._lifecycle = threading.RLock()
        self._cond = threading.Condition(threading.Lock())
        self._session: _Session | None = None
        self._stream: Any = None
        self._file_path: Path | None = None
        self._sample_rate: int = 44100
        self._total_frames: int = 0
        self._frame_pos: int = 0
        self._playing: bool = False
        self._paused: bool = False
        self._volume: float = 0.85
        self._live_rms: float = 0.0
        # Búfer del lector
        self._chunks: deque[np.ndarray] = deque()
        self._buffered: int = 0
        self._read_pos: int = 0
        self._eof: bool = False
        self._generation: int = 0
        self._underruns: int = 0
        # Hubo datos desde el último salto: un búfer vacío ya es un corte real.
        self._primed: bool = False

    @property
    def is_playing(self) -> bool:
        with self._cond:
            return self._playing and not self._paused

    @property
    def is_paused(self) -> bool:
        with self._cond:
            return self._paused

    @property
    def is_loaded(self) -> bool:
        with self._cond:
            return self._session is not None

    @property
    def duration_sec(self) -> float:
        with self._cond:
            return self._duration_unlocked()

    def _duration_unlocked(self) -> float:
        if self._sample_rate <= 0:
            return 0.0
        return self._total_frames / float(self._sample_rate)

    @property
    def current_time_sec(self) -> float:
        with self._cond:
            if self._sample_rate <= 0:
                return 0.0
            return self._frame_pos / float(self._sample_rate)

    @property
    def volume(self) -> float:
        with self._cond:
            return self._volume

    @property
    def live_rms(self) -> float:
        with self._cond:
            return self._live_rms if self._playing and not self._paused else 0.0

    @property
    def underruns(self) -> int:
        """Callbacks que encontraron el búfer vacío en plena reproducción.

        No cuenta el arranque tras `load` o `seek` (el búfer aún no se llenó) ni
        el final del archivo. Mide la inanición del búfer en memoria, no los
        underflows del driver de audio.
        """
        with self._cond:
            return self._underruns

    def set_volume(self, value: float) -> None:
        with self._cond:
            self._volume = float(np.clip(value, 0.0, 1.5))

    def load(self, audio_path: Path | str) -> float:
        """Abre un archivo WAV/FLAC para streaming y retorna su duración en segundos."""
        import soundfile as sf

        path = Path(audio_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Archivo de audio no encontrado: {path}")

        with self._lifecycle:
            self.close()
            fh = sf.SoundFile(str(path), mode="r")
            try:
                sample_rate, total_frames = int(fh.samplerate), len(fh)
            except Exception:
                fh.close()
                raise
            session = _Session(fh)
            session.thread = threading.Thread(
                target=self._reader_loop, args=(session,), daemon=True
            )
            with self._cond:
                self._session = session
                self._file_path = path
                self._sample_rate = sample_rate
                self._total_frames = total_frames
                self._playing = False
                self._paused = False
                self._live_rms = 0.0
                self._underruns = 0
                self._reset_buffer_unlocked(0)
                duration = self._duration_unlocked()
            try:
                session.thread.start()
            except Exception:
                with self._cond:
                    self._session = None
                fh.close()
                raise
            return duration

    # ------------------------------------------------------------ hilo lector
    def _reset_buffer_unlocked(self, frame: int) -> None:
        self._frame_pos = frame
        self._read_pos = frame
        self._chunks.clear()
        self._buffered = 0
        self._eof = False
        self._primed = False
        self._generation += 1
        self._cond.notify_all()

    def _needs_data_unlocked(self, session: _Session) -> bool:
        target = max(self._blocksize, int(self._buffer_sec * self._sample_rate))
        return (
            session is self._session
            and not session.stop.is_set()
            and not self._eof
            and self._buffered < target
        )

    def _fill_buffer(self, session: _Session) -> bool:
        """Lee un bloque de `session` al búfer. Devuelve False si no hacía falta leer."""
        with self._cond:
            if not self._needs_data_unlocked(session):
                return False
            generation = self._generation
            position = self._read_pos
            chunk = max(self._blocksize, int(self._buffer_sec * self._sample_rate) // 4)

        # Fuera del lock: solo el lector de esta sesión toca su archivo.
        try:
            fh = session.fh
            if fh.tell() != position:
                fh.seek(position)
            data = fh.read(chunk, dtype="float32", always_2d=True)
        except Exception as exc:  # un archivo dañado no debe colgar la reproducción
            logger.warning("Error leyendo audio para reproducir: %s", exc)
            with self._cond:
                if session is self._session and generation == self._generation:
                    self._eof = True
            return True
        if data.shape[1] == 1:
            data = np.repeat(data, 2, axis=1)
        elif data.shape[1] > 2:
            data = data[:, :2]

        with self._cond:
            if session is not self._session or generation != self._generation:
                return True  # cambió el archivo o hubo un seek: se descarta
            if len(data):
                self._chunks.append(np.ascontiguousarray(data))
                self._buffered += len(data)
                self._read_pos += len(data)
                self._primed = True
            if len(data) < chunk or self._read_pos >= self._total_frames:
                self._eof = True
            return True

    def _reader_loop(self, session: _Session) -> None:
        try:
            while not session.stop.is_set():
                if self._fill_buffer(session):
                    continue
                with self._cond:
                    # Predicado y espera bajo el mismo lock: no se pierden avisos.
                    while not session.stop.is_set() and not self._needs_data_unlocked(session):
                        if session is not self._session:
                            return
                        self._cond.wait(timeout=0.25)
        finally:
            try:
                session.fh.close()
            except Exception:
                pass

    # --------------------------------------------------------------- callback
    def _callback(
        self,
        outdata: np.ndarray,
        frames: int,
        _time_info: Any,
        _status: Any,
    ) -> None:
        with self._cond:
            if self._session is None or not self._playing or self._paused:
                outdata.fill(0.0)
                self._live_rms = 0.0
                return

            filled = 0
            while filled < frames and self._chunks:
                head = self._chunks[0]
                take = min(frames - filled, len(head))
                outdata[filled:filled + take] = head[:take] * self._volume
                if take == len(head):
                    self._chunks.popleft()
                else:
                    self._chunks[0] = head[take:]
                filled += take
            self._buffered -= filled
            self._frame_pos += filled
            if filled < frames:
                outdata[filled:] = 0.0
                if self._eof and not self._chunks:
                    self._playing = False
                    self._paused = False
                elif self._primed:
                    self._underruns += 1
            np.clip(outdata, -1.0, 1.0, out=outdata)
            played = outdata[:filled]
            self._live_rms = (
                float(np.sqrt(np.mean(np.square(played, dtype=np.float64)))) if filled else 0.0
            )
            self._cond.notify_all()

    def _ensure_stream(self) -> None:
        """Abre el stream de salida una vez por archivo (serializado con `load`/`close`)."""
        with self._lifecycle:
            with self._cond:
                if self._stream is not None or self._session is None:
                    return
                session = self._session
                sample_rate = self._sample_rate
            import sounddevice as sd

            stream = sd.OutputStream(
                samplerate=sample_rate,
                channels=2,
                dtype="float32",
                blocksize=self._blocksize,
                callback=self._callback,
            )
            try:
                stream.start()
            except Exception:
                stream.close()
                raise
            with self._cond:
                if self._session is session:
                    self._stream = stream
                    return
            stream.close()

    def _start_playing(self) -> None:
        """Marca la reproducción y abre el stream; si el stream falla, no queda 'sonando'."""
        try:
            self._ensure_stream()
        except Exception:
            with self._cond:
                self._playing = False
                self._paused = False
            raise

    def play(self) -> None:
        with self._cond:
            if self._session is None:
                return
            if self._frame_pos >= self._total_frames:
                self._reset_buffer_unlocked(0)
            self._playing = True
            self._paused = False
        self._start_playing()

    def pause(self) -> None:
        with self._cond:
            if self._playing:
                self._paused = True

    def toggle_pause(self) -> bool:
        """Alterna entre reproducir y pausar. Retorna True si queda reproduciendo."""
        with self._cond:
            if self._session is None:
                return False
            if self._playing and not self._paused:
                self._paused = True
                return False
            if self._frame_pos >= self._total_frames:
                self._reset_buffer_unlocked(0)
            self._playing = True
            self._paused = False
        self._start_playing()
        return self.is_playing

    def seek(self, target_sec: float) -> float:
        """Salta a `target_sec`; el lector rellena el búfer desde ahí."""
        with self._cond:
            if self._session is None or self._sample_rate <= 0:
                return 0.0
            max_frame = max(0, self._total_frames - 1)
            frame = max(0, min(max_frame, int(target_sec * self._sample_rate)))
            self._reset_buffer_unlocked(frame)
            return self._frame_pos / float(self._sample_rate)

    def stop(self) -> None:
        with self._cond:
            self._playing = False
            self._paused = False
            self._live_rms = 0.0
            if self._session is not None:
                self._reset_buffer_unlocked(0)

    def close(self) -> None:
        """Para el stream y el lector. El archivo lo cierra su propio lector al salir."""
        with self._lifecycle:
            with self._cond:
                session, stream = self._session, self._stream
                self._session, self._stream = None, None
                self._playing = False
                self._paused = False
                self._live_rms = 0.0
                self._chunks.clear()
                self._buffered = 0
                self._frame_pos = 0
                self._total_frames = 0
                if session is not None:
                    session.stop.set()
                self._cond.notify_all()
            if stream is not None:
                for action in (stream.stop, stream.close):
                    try:
                        action()
                    except Exception as exc:
                        logger.debug("Error cerrando stream audio: %s", exc)
            if session is not None and session.thread is not None:
                if session.thread is not threading.current_thread():
                    # Si no termina a tiempo (disco lento), cerrará él su archivo.
                    session.thread.join(timeout=2.0)

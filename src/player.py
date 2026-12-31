"""Motor de reproducción de baja latencia por streaming con `sounddevice` y `soundfile`."""

from __future__ import annotations

import logging
import threading
from collections import deque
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


class RealtimeAudioPlayer:
    """Reproductor estéreo por streaming con Play/Pause, Seek instantáneo y Volumen.

    El callback de audio no lee del disco: un hilo lector llena un búfer en
    memoria (~`buffer_sec` por delante) y el callback solo copia de él, con un
    lock que se mantiene microsegundos. Así un disco lento o la GUI no provocan
    cortes. El hilo lector es el único que toca el archivo; `seek` solo fija la
    nueva posición, vacía el búfer y sube `_generation` para que el lector
    descarte lo que estuviera leyendo de la posición anterior.
    """

    def __init__(self, blocksize: int = 2048, buffer_sec: float = 1.0) -> None:
        self._blocksize = blocksize
        self._buffer_sec = buffer_sec
        self._cond = threading.Condition(threading.Lock())
        self._sf: Any = None
        self._stream: Any = None
        self._file_path: Path | None = None
        self._sample_rate: int = 44100
        self._channels: int = 2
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
        self._reader: threading.Thread | None = None
        self._closing: bool = False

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
            return self._sf is not None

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
        """Veces que el búfer se vació al reproducir (sin contar el arranque tras un salto)."""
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

        self.close()
        with self._cond:
            fh = sf.SoundFile(str(path), mode="r")
            self._sf = fh
            self._file_path = path
            self._sample_rate = int(fh.samplerate)
            self._channels = min(2, max(1, int(fh.channels)))
            self._total_frames = len(fh)
            self._playing = False
            self._paused = False
            self._live_rms = 0.0
            self._underruns = 0
            self._closing = False
            self._reset_buffer_unlocked(0)
            self._reader = threading.Thread(target=self._reader_loop, daemon=True)
            self._reader.start()
            return self._duration_unlocked()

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

    def _fill_buffer(self) -> bool:
        """Lee un bloque del archivo al búfer. Devuelve False si no hacía falta leer."""
        with self._cond:
            fh = self._sf
            target = int(self._buffer_sec * self._sample_rate)
            if fh is None or self._closing or self._eof or self._buffered >= target:
                return False
            generation = self._generation
            position = self._read_pos
            chunk = max(self._blocksize, target // 4)

        # Fuera del lock: solo este hilo toca el archivo.
        if fh.tell() != position:
            fh.seek(position)
        data = fh.read(chunk, dtype="float32", always_2d=True)
        if data.shape[1] == 1:
            data = np.repeat(data, 2, axis=1)
        elif data.shape[1] > 2:
            data = data[:, :2]

        with self._cond:
            if generation != self._generation or self._closing:
                return True  # hubo un seek mientras se leía: se descarta
            if len(data):
                self._chunks.append(np.ascontiguousarray(data))
                self._buffered += len(data)
                self._read_pos += len(data)
                self._primed = True
            if len(data) < chunk:
                self._eof = True
            return True

    def _reader_loop(self) -> None:
        while True:
            with self._cond:
                if self._closing:
                    return
            try:
                if self._fill_buffer():
                    continue
            except Exception as exc:  # un archivo dañado no debe colgar la GUI
                logger.warning("Error leyendo audio para reproducir: %s", exc)
                with self._cond:
                    self._eof = True
            with self._cond:
                if not self._closing:
                    self._cond.wait(timeout=0.05)

    # --------------------------------------------------------------- callback
    def _callback(
        self,
        outdata: np.ndarray,
        frames: int,
        _time_info: Any,
        _status: Any,
    ) -> None:
        with self._cond:
            if self._sf is None or not self._playing or self._paused:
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
        if self._stream is not None:
            return
        import sounddevice as sd

        self._stream = sd.OutputStream(
            samplerate=self._sample_rate,
            channels=2,
            dtype="float32",
            blocksize=self._blocksize,
            callback=self._callback,
        )
        self._stream.start()

    def play(self) -> None:
        with self._cond:
            if self._sf is None:
                return
            if self._frame_pos >= self._total_frames:
                self._reset_buffer_unlocked(0)
            self._playing = True
            self._paused = False
        self._ensure_stream()

    def pause(self) -> None:
        with self._cond:
            if self._playing:
                self._paused = True

    def toggle_pause(self) -> bool:
        """Alterna entre reproducir y pausar. Retorna True si queda reproduciendo."""
        with self._cond:
            if self._sf is None:
                return False
            if self._playing and not self._paused:
                self._paused = True
                return False
            if self._frame_pos >= self._total_frames:
                self._reset_buffer_unlocked(0)
            self._playing = True
            self._paused = False
        self._ensure_stream()
        return True

    def seek(self, target_sec: float) -> float:
        """Salta a `target_sec`; el lector rellena el búfer desde ahí."""
        with self._cond:
            if self._sf is None or self._sample_rate <= 0:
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
            if self._sf is not None:
                self._reset_buffer_unlocked(0)

    def close(self) -> None:
        # Primero el stream (deja de llamar al callback) y el lector; luego el archivo.
        with self._cond:
            self._playing = False
            self._paused = False
            self._live_rms = 0.0
            self._closing = True
            self._cond.notify_all()
            stream, reader = self._stream, self._reader
            self._stream, self._reader = None, None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception as exc:
                logger.debug("Error cerrando stream audio: %s", exc)
        if reader is not None and reader is not threading.current_thread():
            reader.join(timeout=2.0)
        with self._cond:
            if self._sf is not None:
                try:
                    self._sf.close()
                except Exception:
                    pass
                self._sf = None
            self._chunks.clear()
            self._buffered = 0
            self._frame_pos = 0
            self._total_frames = 0

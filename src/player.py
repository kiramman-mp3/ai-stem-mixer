"""Motor de reproducción de baja latencia por streaming con `sounddevice` y `soundfile`."""

from __future__ import annotations

import logging
import threading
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
    """Reproductor estéreo por streaming con Play/Pause, Seek instantáneo y Volumen."""

    def __init__(self, blocksize: int = 2048) -> None:
        self._blocksize = blocksize
        self._lock = threading.RLock()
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

    @property
    def is_playing(self) -> bool:
        with self._lock:
            return self._playing and not self._paused

    @property
    def is_paused(self) -> bool:
        with self._lock:
            return self._paused

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._sf is not None

    @property
    def duration_sec(self) -> float:
        with self._lock:
            if self._sample_rate <= 0:
                return 0.0
            return self._total_frames / float(self._sample_rate)

    @property
    def current_time_sec(self) -> float:
        with self._lock:
            if self._sample_rate <= 0:
                return 0.0
            return self._frame_pos / float(self._sample_rate)

    @property
    def volume(self) -> float:
        with self._lock:
            return self._volume

    @property
    def live_rms(self) -> float:
        with self._lock:
            return self._live_rms if self._playing and not self._paused else 0.0

    def set_volume(self, value: float) -> None:
        with self._lock:
            self._volume = float(np.clip(value, 0.0, 1.5))

    def load(self, audio_path: Path | str) -> float:
        """Abre un archivo WAV/FLAC para streaming y retorna su duración en segundos."""
        import soundfile as sf

        path = Path(audio_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Archivo de audio no encontrado: {path}")

        self.close()
        with self._lock:
            fh = sf.SoundFile(str(path), mode="r")
            self._sf = fh
            self._file_path = path
            self._sample_rate = int(fh.samplerate)
            self._channels = min(2, max(1, int(fh.channels)))
            self._total_frames = len(fh)
            self._frame_pos = 0
            self._playing = False
            self._paused = False
            self._live_rms = 0.0
            return self.duration_sec

    def _callback(
        self,
        outdata: np.ndarray,
        frames: int,
        _time_info: Any,
        _status: Any,
    ) -> None:
        with self._lock:
            if self._sf is None or not self._playing or self._paused:
                outdata.fill(0.0)
                self._live_rms = 0.0
                return

            data = self._sf.read(frames, dtype="float32", always_2d=True)
            n = len(data)
            if n == 0:
                outdata.fill(0.0)
                self._playing = False
                self._paused = False
                self._live_rms = 0.0
                return

            if data.shape[1] == 1 and outdata.shape[1] == 2:
                data = np.repeat(data, 2, axis=1)
            elif data.shape[1] > outdata.shape[1]:
                data = data[:, :outdata.shape[1]]

            scaled = np.clip(data * self._volume, -1.0, 1.0)
            outdata[:n] = scaled
            if n < frames:
                outdata[n:] = 0.0
                self._playing = False
                self._paused = False
            self._frame_pos += n
            self._live_rms = float(np.sqrt(np.mean(np.square(scaled, dtype=np.float64))))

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
        with self._lock:
            if self._sf is None:
                return
            if self._frame_pos >= self._total_frames:
                self._sf.seek(0)
                self._frame_pos = 0
            self._ensure_stream()
            self._playing = True
            self._paused = False

    def pause(self) -> None:
        with self._lock:
            if self._playing:
                self._paused = True

    def toggle_pause(self) -> bool:
        """Alterna entre reproducir y pausar. Retorna True si queda reproduciendo."""
        with self._lock:
            if self._sf is None:
                return False
            if self._playing and not self._paused:
                self._paused = True
                return False
            self._ensure_stream()
            if self._frame_pos >= self._total_frames:
                self._sf.seek(0)
                self._frame_pos = 0
            self._playing = True
            self._paused = False
            return True

    def seek(self, target_sec: float) -> float:
        """Salto instantáneo en 0 ms a `target_sec`."""
        with self._lock:
            if self._sf is None or self._sample_rate <= 0:
                return 0.0
            max_frame = max(0, self._total_frames - 1)
            frame = max(0, min(max_frame, int(target_sec * self._sample_rate)))
            self._sf.seek(frame)
            self._frame_pos = frame
            return self._frame_pos / float(self._sample_rate)

    def stop(self) -> None:
        with self._lock:
            self._playing = False
            self._paused = False
            self._live_rms = 0.0
            if self._sf is not None:
                try:
                    self._sf.seek(0)
                except Exception:
                    pass
                self._frame_pos = 0

    def close(self) -> None:
        with self._lock:
            self._playing = False
            self._paused = False
            self._live_rms = 0.0
            if self._stream is not None:
                try:
                    self._stream.stop()
                    self._stream.close()
                except Exception as exc:
                    logger.debug("Error cerrando stream audio: %s", exc)
                self._stream = None
            if self._sf is not None:
                try:
                    self._sf.close()
                except Exception:
                    pass
                self._sf = None
            self._frame_pos = 0
            self._total_frames = 0

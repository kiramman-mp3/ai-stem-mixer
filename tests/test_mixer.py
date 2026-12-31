"""Pruebas unitarias para el Módulo 4 (`src/mixer.py`)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf

from src.db import DatabaseManager, StemCacheRecord, TrackMetadata
from src.mixer import (
    StemMixer,
    TransitionStrategy,
    align_beat_transient,
    apply_progressive_highpass,
    apply_progressive_lowpass,
    apply_tempo_ramp,
    choose_transition_strategy,
    compute_beatmatch_rate,
    compute_vocal_ducking_envelope,
    find_first_active_beat_sample,
    find_highlight_cue_in,
    find_highlight_cue_out,
    fit_stem_gains,
    fit_transition_bars,
    refine_beatmatch,
    render_transition_window,
    soft_limit_master,
)
from src.sequencer import SequencedStep, TransitionEdge


def _track(
    track_id: int,
    bpm: float = 124.0,
    camelot: str = "8A",
    v_in: float = 0.1,
    v_out: float = 0.1,
) -> TrackMetadata:
    return TrackMetadata(
        id=track_id,
        file_hash=f"h{track_id}",
        file_path=f"/music/t{track_id}.wav",
        file_name=f"t{track_id}.wav",
        file_size_bytes=100,
        duration_sec=180.0,
        sample_rate=44100,
        bpm=bpm,
        beat_grid=[0.0, 0.5],
        downbeat_grid=[0.0],
        rms_energy=0.2,
        key_musical="A minor",
        camelot_code=camelot,
        intro_start_sec=0.0,
        intro_end_sec=16.0,
        outro_start_sec=150.0,
        outro_end_sec=180.0,
        vocal_ratio_intro=v_in,
        vocal_ratio_outro=v_out,
    )


def _build_library(
    root: Path,
    sr: int = 8000,
    bpms: tuple[float, ...] = (120.0, 123.0),
    seconds: int = 20,
) -> tuple[DatabaseManager, list[SequencedStep]]:
    """Crea pistas sintéticas con stems en caché y devuelve la base y el plan."""
    db = DatabaseManager(root / "e2e.db")
    steps: list[SequencedStep] = []
    rng = np.random.default_rng(7)
    for idx, bpm in enumerate(bpms, start=1):
        orig_path = root / f"track_{idx}.wav"
        stem_dir = root / f"stems_{idx}"
        stem_dir.mkdir()
        n = sr * seconds
        parts = {
            k: (rng.normal(0, 0.05, size=(n, 2))).astype(np.float32)
            for k in ("vocals", "drums", "bass", "other")
        }
        orig = sum(parts.values())
        sf.write(str(orig_path), orig, sr, subtype="PCM_24")
        for k, arr in parts.items():
            sf.write(str(stem_dir / f"{k}.wav"), arr, sr, subtype="PCM_24")

        beat = 60.0 / bpm
        meta = TrackMetadata(
            file_hash=f"h_{idx}",
            file_path=str(orig_path),
            file_name=orig_path.name,
            file_size_bytes=orig_path.stat().st_size,
            duration_sec=float(seconds),
            sample_rate=sr,
            bpm=bpm,
            beat_grid=[i * beat for i in range(int(seconds / beat))],
            downbeat_grid=[i * beat * 4 for i in range(int(seconds / (beat * 4)))],
            rms_energy=0.15,
            key_musical="A minor",
            camelot_code="8A",
            intro_start_sec=0.0,
            intro_end_sec=seconds * 0.2,
            outro_start_sec=seconds * 0.7,
            outro_end_sec=float(seconds),
            vocal_ratio_intro=0.1,
            vocal_ratio_outro=0.2,
        )
        tid = db.upsert_track(meta)
        db.upsert_stems_cache(
            StemCacheRecord(
                track_id=tid,
                file_hash=meta.file_hash,
                model_name="htdemucs",
                cache_dir=str(stem_dir),
                vocals_path=str(stem_dir / "vocals.wav"),
                drums_path=str(stem_dir / "drums.wav"),
                bass_path=str(stem_dir / "bass.wav"),
                other_path=str(stem_dir / "other.wav"),
                sample_rate=sr,
                normalized_peak_db=-1.0,
            )
        )
        saved = db.get_track_by_hash(meta.file_hash)
        assert saved is not None
        steps.append(SequencedStep(position=idx - 1, track=saved))
    return db, steps


class _StubBrain:
    """Red falsa que siempre sugiere lo mismo, para comprobar que no altera el audio."""

    def __init__(self, suggestion: str) -> None:
        self.suggestion = suggestion
        self.calls = 0

    def predict(self, *_args: object) -> SimpleNamespace:
        self.calls += 1
        return SimpleNamespace(
            strategy_name=self.suggestion,
            swap_point=0.45,
            ducking_depth=0.7,
            filter_intensity=0.4,
        )


class _ValidatedBrain(_StubBrain):
    """Red falsa con la estrategia validada y, según el caso, sus parámetros."""

    validated = True

    def __init__(self, suggestion: str, params_validated: bool) -> None:
        super().__init__(suggestion)
        self.params_validated = params_validated


class TestMixer(unittest.TestCase):
    def test_choose_transition_strategy(self) -> None:
        t_a = _track(1, v_out=0.1)
        t_b = _track(2, v_in=0.1)
        compat_edge = TransitionEdge(1, 2, 1.0, 0.01, True, 0.0, True)
        self.assertEqual(
            choose_transition_strategy(t_a, t_b, compat_edge),
            TransitionStrategy.BASS_SWAP,
        )

        t_a_vox = _track(1, v_out=0.55)
        t_b_inst = _track(2, v_in=0.10)
        self.assertEqual(
            choose_transition_strategy(t_a_vox, t_b_inst, compat_edge),
            TransitionStrategy.ACAPELLA_OUT,
        )

        clash_edge = TransitionEdge(1, 2, 40.0, 0.33, False, 5.0, False)
        t_b_clash = _track(2, bpm=165.0, v_in=0.1)
        self.assertEqual(
            choose_transition_strategy(t_a, t_b_clash, clash_edge),
            TransitionStrategy.DRUM_ROLL_CUT,
        )

        # Tempo imposible de cuadrar aunque la tonalidad encaje: nunca bass_swap desfasado
        harmonic_far_bpm = TransitionEdge(1, 2, 20.0, 0.13, False, 0.0, True)
        t_b_far = _track(2, bpm=140.0, v_in=0.1)
        self.assertEqual(
            choose_transition_strategy(t_a, t_b_far, harmonic_far_bpm),
            TransitionStrategy.DRUM_ROLL_CUT,
        )
        self.assertEqual(
            choose_transition_strategy(t_a, t_b_far, None),
            TransitionStrategy.DRUM_ROLL_CUT,
        )

    def test_unmatchable_tempo_overrides_user_strategy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db, steps = _build_library(root, bpms=(120.0, 140.0))
            with self.assertLogs("src.mixer", level="WARNING"):
                res = StemMixer(db).render_mix(
                    steps,
                    root / "set.wav",
                    strategy_overrides={("h_1", "h_2"): TransitionStrategy.BASS_SWAP},
                )
            self.assertEqual(res.transitions[0].strategy, TransitionStrategy.DRUM_ROLL_CUT)
            self.assertEqual(res.transitions[0].stretch_rate, 1.0)

    def test_soft_limit_master_prevents_clipping(self) -> None:
        sr = 44100
        loud = np.ones((2, 2048), dtype=np.float32) * 2.5
        limited = soft_limit_master(loud, sr, ceiling_db=-0.5)
        ceiling = float(10.0 ** (-0.5 / 20.0))
        self.assertLessEqual(float(np.max(np.abs(limited))), ceiling + 1e-4)

    def test_soft_limit_master_leaves_signal_below_ceiling_untouched(self) -> None:
        # El limitador anterior saturaba todo lo que pasaba de −3,5 dBFS.
        sr = 44100
        t = np.arange(sr, dtype=np.float32) / sr
        tone = 0.88 * np.sin(2 * np.pi * 440 * t)
        stereo = np.vstack([tone, tone]).astype(np.float32)
        np.testing.assert_array_equal(soft_limit_master(stereo, sr, ceiling_db=-1.0), stereo)

    def test_limit_peaks_carries_release_across_blocks(self) -> None:
        from src.dsp import limit_peaks

        sr = 44100
        quiet = np.full((2, sr), 0.3, dtype=np.float32)
        out, state = limit_peaks(quiet, sr, initial_attenuation_db=6.0, release_db_per_sec=30.0)
        # Empieza atenuado ~6 dB y se recupera a 30 dB/s, sin saltar a 0 dB.
        self.assertAlmostEqual(float(out[0, 0]), 0.3 * 10 ** (-6.0 / 20.0), places=3)
        self.assertTrue(np.all(np.diff(out[0]) >= -1e-7))
        np.testing.assert_array_equal(out[:, sr // 2:], quiet[:, sr // 2:])
        self.assertEqual(state, 0.0)

    def test_splices_never_exceed_the_louder_side(self) -> None:
        from src.mixer import _splice_fades

        fade_out, fade_in = _splice_fades(661)
        np.testing.assert_allclose(fade_out + fade_in, 1.0, atol=1e-6)
        ceiling = float(10.0 ** (-1.0 / 20.0))
        a = np.full((2, 3000), ceiling, dtype=np.float32)
        joined = StemMixer._concat_with_micro_xfade([a, a.copy()], 661)
        self.assertLessEqual(float(np.max(np.abs(joined))), ceiling + 1e-6)

    def test_soft_limit_master_ramps_gain_and_keeps_stereo_image(self) -> None:
        sr = 44100
        t = np.arange(sr, dtype=np.float64) / sr
        base = 0.4 * np.sin(2 * np.pi * 60 * t)
        base[sr // 2:sr // 2 + 200] += 1.5  # golpe aislado muy por encima del techo
        stereo = np.vstack([base, 0.5 * base]).astype(np.float32)
        out = soft_limit_master(stereo, sr, ceiling_db=-1.0)

        ceiling = float(10.0 ** (-1.0 / 20.0))
        self.assertLessEqual(float(np.max(np.abs(out))), ceiling + 1e-6)
        np.testing.assert_allclose(out[1], 0.5 * out[0], atol=1e-6)
        # La ganancia empieza a bajar antes del golpe (anticipación) y no salta.
        hit = sr // 2
        before = out[0, hit - 400:hit - 300] / stereo[0, hit - 400:hit - 300]
        self.assertTrue(np.all(before > 0.99))
        idx = np.flatnonzero(np.abs(stereo[0]) > 0.05)
        gain = out[0, idx] / stereo[0, idx]
        neighbours = np.diff(idx) == 1  # solo muestras contiguas
        self.assertLess(float(np.max(np.abs(np.diff(gain)[neighbours]))), 0.01)
        # Lejos del golpe, la señal vuelve a quedar intacta.
        np.testing.assert_array_equal(out[:, -sr // 4:], stereo[:, -sr // 4:])

    def test_render_all_three_strategies(self) -> None:
        sr = 8000
        bar_samples = 400
        length = bar_samples * 16
        stems_a = {
            name: np.ones((2, length), dtype=np.float32) * 0.2
            for name in ("vocals", "drums", "bass", "other")
        }
        stems_b = {
            name: np.ones((2, length), dtype=np.float32) * 0.2
            for name in ("vocals", "drums", "bass", "other")
        }

        for strategy in (
            TransitionStrategy.BASS_SWAP,
            TransitionStrategy.STEM_SWAP,
            TransitionStrategy.ACAPELLA_OUT,
            TransitionStrategy.DRUM_ROLL_CUT,
            TransitionStrategy.FILTER_SWEEP,
        ):
            out = render_transition_window(
                stems_a, stems_b, sr, strategy, bar_samples, harmonic_compatible=False, bpm_a=124.0
            )
            self.assertEqual(out.shape[0], 2)
            self.assertGreater(out.shape[1], 0)

    def test_dsp_effects_preserve_shape(self) -> None:
        sr = 8000
        audio = np.random.default_rng(42).normal(0, 0.2, size=(2, 4000)).astype(np.float32)
        hpf = apply_progressive_highpass(audio, sr, num_slices=8)
        self.assertEqual(hpf.shape, audio.shape)

    def test_compute_beatmatch_rate_half_double_time(self) -> None:
        self.assertAlmostEqual(compute_beatmatch_rate(99.38, 198.76), 1.0, places=3)
        self.assertAlmostEqual(compute_beatmatch_rate(124.0, 120.0), 124.0 / 120.0, places=3)
        self.assertEqual(compute_beatmatch_rate(90.0, 140.0), 1.0)  # Fuera de rango seguro

    def test_find_first_active_beat_skips_silence(self) -> None:
        sr = 8000
        stems = {
            name: np.zeros((2, sr * 4), dtype=np.float32)
            for name in ("vocals", "drums", "bass", "other")
        }
        stems["drums"][:, sr * 2:] = 0.25
        track = _track(1)
        idx = find_first_active_beat_sample(stems, sr, track)
        self.assertGreaterEqual(idx, sr * 1)

    def test_pro_dj_dsp_helpers(self) -> None:
        sr = 8000
        audio = np.random.default_rng(7).normal(0, 0.2, size=(2, 4000)).astype(np.float32)
        lpf = apply_progressive_lowpass(audio, sr, num_slices=8)
        self.assertEqual(lpf.shape, audio.shape)

        vox = np.zeros((2, 4000), dtype=np.float32)
        vox[:, 1000:2000] = 0.8
        duck = compute_vocal_ducking_envelope(vox, sr, depth=0.5)
        self.assertEqual(len(duck), 4000)
        self.assertLess(float(np.mean(duck[1200:1800])), 0.7)

        drums = np.zeros((2, 2000), dtype=np.float32)
        drums[:, 1050] = 0.9
        self.assertEqual(align_beat_transient(drums, 1000, sr, search_ms=80), 1050)

    def test_highlight_cue_in_and_out(self) -> None:
        sr = 1000
        total = sr * 100  # 100s
        stems = {
            name: np.ones((2, total), dtype=np.float32) * 0.05
            for name in ("vocals", "drums", "bass", "other")
        }
        # Drop destacado en el segundo 18 (18% de la pista) y coro fuerte en 55s
        stems["drums"][:, sr * 18:sr * 30] = 0.5
        stems["bass"][:, sr * 18:sr * 30] = 0.5
        stems["drums"][:, sr * 52:sr * 66] = 0.6
        stems["other"][:, sr * 52:sr * 66] = 0.5
        track = _track(1)
        cue_in = find_highlight_cue_in(stems, sr, track)
        self.assertGreaterEqual(cue_in, sr * 16)
        self.assertLessEqual(cue_in, sr * 22)

        cue_out = find_highlight_cue_out(stems, sr, track, prev_offset=cue_in, trans_samples=sr * 8)
        self.assertGreaterEqual(cue_out, sr * 48)
        self.assertLessEqual(cue_out, sr * 68)

    def test_fit_stem_gains_recovers_original_balance(self) -> None:
        rng = np.random.default_rng(99)
        n = 4096
        base = {
            k: rng.normal(0, 0.1, size=(2, n)).astype(np.float32)
            for k in ("vocals", "drums", "bass", "other")
        }
        true_gains = {"vocals": 1.3, "drums": 1.5, "bass": 0.6, "other": 0.9}
        orig = sum(base[k] * true_gains[k] for k in true_gains)
        fitted = fit_stem_gains(base, orig)
        for k, expected in true_gains.items():
            self.assertAlmostEqual(fitted[k], expected, places=2)

    def test_apply_tempo_ramp_and_end_to_end_streaming_render(self) -> None:
        sr = 8000
        sig = np.sin(np.linspace(0, 400, sr * 2, dtype=np.float32))[None, :].repeat(2, 0) * 0.2
        ramped = apply_tempo_ramp(sig, sr, start_rate=1.04, end_rate=1.0)
        self.assertEqual(ramped.shape[0], 2)
        self.assertGreater(ramped.shape[1], 0)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db, steps = _build_library(root, sr=sr)
            mixer = StemMixer(db)
            out_wav = root / "master.wav"
            res = mixer.render_mix(
                steps,
                out_wav,
                strategy_overrides={("h_1", "h_2"): TransitionStrategy.FILTER_SWEEP},
            )
            self.assertTrue(out_wav.is_file())
            self.assertEqual(res.transitions[0].strategy, TransitionStrategy.FILTER_SWEEP)
            quality = res.transitions[0].quality
            assert quality is not None
            self.assertIsNotNone(quality.beat_offset_ms)
            self.assertIsNotNone(res.master_peak_dbfs)
            assert res.master_peak_dbfs is not None
            self.assertLessEqual(res.master_peak_dbfs, -0.9)  # techo del limitador: -1 dBFS
            # El pico informado es el del archivo escrito, empalmes incluidos.
            written, _ = sf.read(str(out_wav), dtype="float64", always_2d=True)
            written_peak = 20.0 * np.log10(float(np.max(np.abs(written))))
            self.assertAlmostEqual(res.master_peak_dbfs, written_peak, delta=0.05)
            self.assertGreater(res.duration_sec, 10.0)
            # stem_gains debe haberse cacheado en SQLite
            rec1 = db.get_stems_by_hash("h_1")
            assert rec1 is not None
            self.assertIsNotNone(rec1.stem_gains)

            prev_wav = root / "preview.wav"
            prev_res = mixer.render_transition_preview(
                steps[0], steps[1], prev_wav, strategy_override=TransitionStrategy.BASS_SWAP
            )
            self.assertTrue(prev_wav.is_file())
            self.assertEqual(prev_res.transitions[0].strategy, TransitionStrategy.BASS_SWAP)

    def test_brain_suggestion_never_changes_audio(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db, steps = _build_library(root)
            plain = StemMixer(db).render_mix(steps, root / "plain.wav")
            brain = _StubBrain("drum_roll_cut")
            advised = StemMixer(db, brain=brain).render_mix(steps, root / "advised.wav")

            self.assertEqual(brain.calls, 1)
            self.assertEqual(plain.transitions[0].strategy, advised.transitions[0].strategy)
            self.assertIsNone(plain.transitions[0].brain_suggestion)
            self.assertEqual(advised.transitions[0].brain_suggestion, "drum_roll_cut")
            audio_plain, _ = sf.read(str(plain.output_path))
            audio_advised, _ = sf.read(str(advised.output_path))
            np.testing.assert_array_equal(audio_plain, audio_advised)

    def test_validated_brain_params_shape_the_audio_only_when_validated(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db, steps = _build_library(root)
            renders = {}
            for name, params_ok in (("off", False), ("on", True)):
                mixer = StemMixer(
                    db, brain=_ValidatedBrain("bass_swap", params_ok), brain_decides=True
                )
                renders[name] = mixer.render_mix(steps, root / f"{name}.wav")
            self.assertEqual(renders["on"].transitions[0].strategy, TransitionStrategy.BASS_SWAP)
            self.assertIsNone(renders["off"].transitions[0].brain_params)
            self.assertEqual(renders["on"].transitions[0].brain_params, (0.45, 0.7, 0.4))
            audio_off, _ = sf.read(str(renders["off"].output_path))
            audio_on, _ = sf.read(str(renders["on"].output_path))
            self.assertEqual(audio_off.shape, audio_on.shape)
            self.assertFalse(np.allclose(audio_off, audio_on))

            # Si el usuario fuerza la estrategia, decide él: sin parámetros de la red.
            forced = StemMixer(
                db, brain=_ValidatedBrain("bass_swap", True), brain_decides=True
            ).render_mix(
                steps,
                root / "forced.wav",
                strategy_overrides={
                    (steps[0].track.file_hash, steps[1].track.file_hash):
                        TransitionStrategy.BASS_SWAP
                },
            )
            self.assertEqual(forced.transitions[0].strategy, TransitionStrategy.BASS_SWAP)
            self.assertIsNone(forced.transitions[0].brain_params)

            # La red propone un corte en un par que cuadra: deciden las reglas, sin parámetros.
            fallback = StemMixer(
                db, brain=_ValidatedBrain("drum_roll_cut", True), brain_decides=True
            ).render_mix(steps, root / "fallback.wav")
            self.assertNotEqual(
                fallback.transitions[0].strategy, TransitionStrategy.DRUM_ROLL_CUT
            )
            self.assertIsNone(fallback.transitions[0].brain_params)

    def test_transition_bars_are_configurable(self) -> None:
        sr = 8000
        bar = int(sr * 2.0)  # 120 BPM
        n = bar * 40
        stems = {
            k: np.ones((2, n), dtype=np.float32) * 0.1
            for k in ("vocals", "drums", "bass", "other")
        }
        for bars in (4, 16):
            out = render_transition_window(
                stems, stems, sr, TransitionStrategy.BASS_SWAP, bar, transition_bars=bars
            )
            self.assertEqual(out.shape[1], bar * bars)
        cut = render_transition_window(
            stems, stems, sr, TransitionStrategy.DRUM_ROLL_CUT, bar, transition_bars=16
        )
        self.assertEqual(cut.shape[1], bar * 4 * 2)  # 4 compases de loop + 4 de entrada de B

        with self.assertRaises(ValueError):
            StemMixer(None, transition_bars=5)  # type: ignore[arg-type]

    def test_bass_swap_happens_on_last_downbeat_by_default(self) -> None:
        sr = 8000
        bar = sr * 2
        bars = 16
        n = bar * bars
        silent = {k: np.zeros((2, n), dtype=np.float32) for k in ("vocals", "drums", "other")}
        stems_a = {**silent, "bass": np.ones((2, n), dtype=np.float32)}
        stems_b = {**silent, "bass": np.ones((2, n), dtype=np.float32) * -1.0}
        out = render_transition_window(
            stems_a, stems_b, sr, TransitionStrategy.BASS_SWAP, bar, transition_bars=bars
        )
        # Durante los 16 compases suena solo el bajo de A; el de B entra en el compás 17.
        # (El ajuste de nivel sube un poco el final para compensar la rampa del swap.)
        np.testing.assert_allclose(out[:, : n - 2048], 1.0, atol=0.05)
        self.assertLess(float(out[0, -1]), 0.0)

    def test_fit_transition_bars_shrinks_for_short_tracks(self) -> None:
        bar = 100
        self.assertEqual(fit_transition_bars(16, bar, 10_000, 10_000), 16)
        self.assertEqual(fit_transition_bars(16, bar, 1_000, 10_000), 4)
        self.assertEqual(fit_transition_bars(32, bar, 10_000, 1_700), 8)

    def test_refine_beatmatch_corrects_drift_and_phase(self) -> None:
        from src.quality import beat_offset_ms

        sr = 8000

        def clicks(seconds: float, bpm: float, start_sec: float = 0.0) -> np.ndarray:
            out = np.zeros((2, int(sr * seconds)), dtype=np.float32)
            t = start_sec
            while t < seconds - 0.01:
                i = int(t * sr)
                out[:, i:i + 40] = 0.8
                t += 60.0 / bpm
            return out

        bars16 = 16 * 4 * 0.5  # 32 s a 120 BPM
        drums_a = clicks(bars16, 120.0)
        # B va de verdad a 120,5 BPM (los metadatos dirían 120) y su rejilla está
        # desplazada respecto a la entrada estimada (10 s).
        drums_b = clicks(60.0, 120.5, start_sec=0.07)
        entry = sr * 10

        def offset_after(entry_idx: int, rate: float) -> float:
            n_src = int(drums_a.shape[1] * rate)
            src = drums_b[:, entry_idx:entry_idx + n_src]
            x_new = np.linspace(0.0, src.shape[1] - 1, drums_a.shape[1])
            stretched = np.stack([np.interp(x_new, np.arange(src.shape[1]), ch) for ch in src])
            last = drums_a.shape[1] - sr * 4
            off = beat_offset_ms(drums_a[:, last:], stretched[:, last:], sr, 120.0)
            assert off is not None
            return off

        self.assertGreater(offset_after(entry, 1.0), 40.0)
        new_entry, new_rate = refine_beatmatch(drums_a, drums_b, entry, 1.0, sr, 120.0)
        self.assertAlmostEqual(new_rate, 120.0 / 120.5, delta=0.0006)
        self.assertLess(offset_after(new_entry, new_rate), 8.0)

    def test_refine_beatmatch_fixes_one_beat_bar_error(self) -> None:
        sr = 8000

        def kicks_on_1_and_3(seconds: float, start_sec: float) -> np.ndarray:
            out = np.zeros((2, int(sr * seconds)), dtype=np.float32)
            t = start_sec
            while t < seconds - 0.01:
                out[:, int(t * sr):int(t * sr) + 40] = 0.8
                t += 1.0  # 120 BPM: bombo cada dos beats
            return out

        drums_a = kicks_on_1_and_3(32.0, 0.0)
        # La entrada estimada de B cae en el 2 del compás: sus bombos llegan medio
        # segundo (un beat) más tarde, en los contratiempos de A.
        drums_b = kicks_on_1_and_3(60.0, 10.5)
        entry = sr * 10
        new_entry, new_rate = refine_beatmatch(drums_a, drums_b, entry, 1.0, sr, 120.0)
        self.assertAlmostEqual(new_entry / sr, 10.5, delta=0.01)
        self.assertAlmostEqual(new_rate, 1.0, delta=0.001)

    def test_time_stretch_fails_clearly_instead_of_resampling(self) -> None:
        import builtins
        from unittest.mock import patch

        from src.dsp import TimeStretchUnavailableError, time_stretch_stem

        real_import = builtins.__import__

        def no_pedalboard(name: str, *args: object, **kwargs: object) -> object:
            if name == "pedalboard":
                raise ImportError("sin pedalboard")
            return real_import(name, *args, **kwargs)

        audio = np.zeros((2, 4410), dtype=np.float32)
        with patch("builtins.__import__", no_pedalboard), patch(
            "src.dsp.shutil.which", return_value=None
        ):
            with self.assertRaises(TimeStretchUnavailableError) as ctx:
                time_stretch_stem(audio, 44100, 1.03)
            # Sin cambio de tempo no hace falta ningún motor.
            self.assertEqual(time_stretch_stem(audio, 44100, 1.0).shape[1], 4410)
        self.assertIn("pedalboard", str(ctx.exception))
        self.assertIn("rubberband", str(ctx.exception))

    def test_time_stretch_keeps_beat_timing(self) -> None:
        from src.dsp import time_stretch_stem
        from src.quality import onset_envelope, onset_hop

        sr = 22050
        src = np.zeros((2, sr * 30), dtype=np.float32)
        period = 60.0 / 103.55
        for k in range(int(29.5 / period)):
            i = int(k * period * sr)
            src[:, i:i + 100] = 0.8
        rate = 0.9905
        out = time_stretch_stem(src, sr, rate)
        # Los golpes deben caer donde dice el factor: k * period / rate
        env = onset_envelope(out, sr)
        hop = onset_hop(sr)
        expected = [int(k * period / rate * sr / hop) for k in range(5, int(28.0 / period))]
        errors = []
        for ms in expected:
            lo, hi = max(0, ms - 40), min(env.size, ms + 40)
            errors.append(abs(lo + int(np.argmax(env[lo:hi])) - ms))
        self.assertLess(max(errors), 4, "el time-stretch desplaza los golpes")

    def test_drum_roll_cut_loops_drums_and_cuts_bass(self) -> None:
        sr = 8000
        bar = sr * 2  # 120 BPM
        n = bar * 8
        rng = np.random.default_rng(5)
        drums_a = np.zeros((2, n), dtype=np.float32)
        drums_a[:, :bar] = rng.normal(0, 0.2, (2, bar)).astype(np.float32)
        drums_a[:, bar:] = 0.9  # si el loop no se usara, se oiría esto
        stems_a = {
            "drums": drums_a,
            "bass": np.ones((2, n), dtype=np.float32) * 0.5,
            "vocals": np.zeros((2, n), dtype=np.float32),
            "other": np.zeros((2, n), dtype=np.float32),
        }
        stems_b = {k: np.ones((2, n), dtype=np.float32) * 0.1 for k in stems_a}
        out = render_transition_window(stems_a, stems_b, sr, TransitionStrategy.DRUM_ROLL_CUT, bar)

        # Compases 2 y 3: el mismo compás de batería de A, sin bajo ni la batería real.
        inner = slice(200, bar - 200)
        np.testing.assert_allclose(out[:, bar:2 * bar][:, inner], drums_a[:, inner], atol=1e-6)
        np.testing.assert_allclose(out[:, 2 * bar:3 * bar][:, inner], drums_a[:, inner], atol=1e-6)
        # Redoble: la segunda mitad del compás 4 repite el primer medio beat.
        half = bar // 8
        roll_start = 3 * bar + bar // 2
        np.testing.assert_allclose(
            out[:, roll_start + 100:roll_start + half - 200],
            out[:, roll_start + half + 100:roll_start + 2 * half - 200],
            atol=1e-6,
        )
        # B entra de golpe con sus 4 stems.
        np.testing.assert_allclose(out[:, 4 * bar:], 0.4, atol=1e-6)

    def test_build_drum_loop_has_no_clicks_at_seams(self) -> None:
        from src.transitions import build_drum_loop

        bar = np.ones((2, 1600), dtype=np.float32) * 0.5
        loop = build_drum_loop(bar, 4)
        self.assertEqual(loop.shape, (2, 6400))
        self.assertLess(float(np.max(np.abs(np.diff(loop, axis=1)))), 0.05)


if __name__ == "__main__":
    unittest.main()


def _band_noise(n: int, sr: int, seed: int, band: tuple[float, float]) -> np.ndarray:
    """Ruido rosa estéreo limitado a `band`, normalizado a un RMS fijo."""
    rng = np.random.default_rng(seed)
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    freqs[0] = freqs[1]
    spec = np.fft.rfft(rng.normal(size=(2, n)), axis=1) / np.sqrt(freqs)
    spec *= (freqs >= band[0]) & (freqs <= band[1])
    x = np.fft.irfft(spec, n=n, axis=1)
    return (x / np.sqrt(np.mean(x ** 2)) * 0.05).astype(np.float32)


class TestTransitionLevel(unittest.TestCase):
    """Con A y B igual de fuertes, ningún compás del cruce debe hundirse ni saltar."""

    SR = 22050
    BARS = 16
    BANDS = {"vocals": (200, 5000), "drums": (40, 15000), "bass": (35, 200), "other": (100, 10000)}

    def _stems(self, seed: int, bar: int) -> dict[str, np.ndarray]:
        n = bar * self.BARS
        return {
            k: _band_noise(n, self.SR, seed * 10 + i, band)
            for i, (k, band) in enumerate(self.BANDS.items())
        }

    def test_every_bar_stays_within_1_5_db(self) -> None:
        from src.quality import rms_db
        from src.mixer import LONG_STRATEGIES
        from src.transitions import render_transition_window

        bar = self.SR * 2
        stems_a, stems_b = self._stems(1, bar), self._stems(2, bar)
        ref = rms_db(sum(stems_a.values()))
        for strategy in LONG_STRATEGIES:
            for harmonic in (True, False):
                audio = render_transition_window(
                    stems_a, stems_b, self.SR, strategy, bar,
                    harmonic_compatible=harmonic, transition_bars=self.BARS,
                )
                levels = [rms_db(audio[:, i * bar:(i + 1) * bar]) - ref for i in range(self.BARS)]
                with self.subTest(strategy=strategy.value, harmonic=harmonic):
                    self.assertLess(max(abs(x) for x in levels), 1.5, levels)

    def test_level_ride_only_boosts_and_is_capped(self) -> None:
        from src.transitions import MAX_LEVEL_RIDE_DB, ride_crossfade_level

        bar = 1000
        rng = np.random.default_rng(3)
        a = rng.normal(0.0, 0.1, (2, 8 * bar)).astype(np.float32)
        loud = ride_crossfade_level(a * 2.0, a, a, bar)
        np.testing.assert_allclose(loud, 1.0)
        dip = ride_crossfade_level(a * 0.3, a, a, bar)
        self.assertAlmostEqual(float(dip.max()), 10 ** (MAX_LEVEL_RIDE_DB / 20), places=4)
        # En los extremos vuelve a 1 para empalmar sin escalón con los cuerpos.
        self.assertAlmostEqual(float(dip[0]), 1.0, places=4)
        self.assertAlmostEqual(float(dip[-1]), 1.0, places=4)
        np.testing.assert_allclose(ride_crossfade_level(a[:, :10], a, a, bar), 1.0)
        np.testing.assert_allclose(ride_crossfade_level(a, a[:, :bar], a, bar), 1.0)

    def test_level_ride_skips_silence_and_respects_headroom(self) -> None:
        from src.transitions import ride_crossfade_level

        bar = 1000
        rng = np.random.default_rng(4)
        a = rng.normal(0.0, 0.1, (2, 8 * bar)).astype(np.float32)
        tail = a * 1e-4  # cola de reverb a unos -80 dBFS: no se sube
        np.testing.assert_allclose(ride_crossfade_level(tail * 0.5, tail, tail, bar), 1.0)
        hot = np.clip(a * 8.0, -0.88, 0.88)  # picos a -1,1 dBFS: no cabe subir
        gains = ride_crossfade_level(hot * 0.95, hot, hot, bar)
        self.assertLess(float((np.abs(hot * 0.95) * gains).max()), 0.892)

    def test_drum_roll_cut_is_not_level_ridden(self) -> None:
        from unittest.mock import patch

        from src.transitions import TransitionStrategy, render_transition_window

        sr, bar = 8000, 8000
        stems = {k: np.full((2, bar * 8), 0.1, dtype=np.float32)
                 for k in ("vocals", "drums", "bass", "other")}
        with patch("src.transitions.ride_crossfade_level") as ride:
            render_transition_window(stems, stems, sr, TransitionStrategy.DRUM_ROLL_CUT, bar)
        ride.assert_not_called()

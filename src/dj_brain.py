"""Red neuronal PyTorch (Transformer + ResNet) que sugiere estrategias DJ.

El preentrenamiento (`train_curriculum`) usa ejemplos sintéticos etiquetados por
las reglas de `src.transitions.choose_transition_strategy`, así que con él la red
solo imita esas reglas y es asesora: su sugerencia se muestra y se registra, pero
no cambia el audio. `src.brain_training` la ajusta después con transiciones reales
medidas; si en pares no vistos elige mejor que las reglas queda `validated` y
`StemMixer(brain_decides=True)` le deja decidir.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import ANALYSIS_VERSION, DATA_DIR, DEFAULT_DEMUCS_MODEL
from src.quality import QUALITY_METRICS_VERSION

logger = logging.getLogger(__name__)

DEFAULT_BRAIN_WEIGHTS_PATH: Path = DATA_DIR / "dj_brain.pt"

STRATEGY_ORDER: tuple[str, ...] = (
    "bass_swap",
    "stem_swap",
    "acapella_out",
    "drum_roll_cut",
    "filter_sweep",
)
STRATEGY_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(STRATEGY_ORDER)}


@dataclass(frozen=True, slots=True)
class DJBrainPrediction:
    """Salida de inferencia de DeepDJTransitionNet para un par de canciones."""

    strategy_name: str
    probabilities: dict[str, float]
    swap_point: float
    ducking_depth: float
    filter_intensity: float
    layer_activations: list[float]


@dataclass(frozen=True, slots=True)
class TrainingReport:
    """Métricas de entrenamiento y validación de DeepDJTransitionNet."""

    epochs: int
    train_loss: float
    val_accuracy: float
    param_count: int
    weights_path: Path


@dataclass(frozen=True, slots=True)
class NeuralVerificationReport:
    """Resultado de comprobación real de construcción y flujo de las redes neuronales."""

    dj_net_ok: bool
    dj_net_params: int
    dj_net_layers: int
    dj_net_grad_ok: bool
    dj_net_checkpoint_exists: bool
    demucs_ok: bool
    demucs_model: str
    demucs_params: int
    device: str
    summary: str


def extract_stem_energy_matrix(
    stems: dict[str, np.ndarray],
    slots: int = 8,
) -> np.ndarray:
    """Extrae una matriz `(slots, 4)` de energía RMS normalizada por stem."""
    names = ("vocals", "drums", "bass", "other")
    mat = np.zeros((slots, 4), dtype=np.float32)
    if not stems:
        return mat

    min_len = min((stems[k].shape[-1] for k in names if k in stems), default=0)
    if min_len < slots:
        return mat

    hop = max(1, min_len // slots)
    for s_idx in range(slots):
        start = s_idx * hop
        end = min_len if s_idx == slots - 1 else (s_idx + 1) * hop
        for c_idx, name in enumerate(names):
            arr = stems.get(name)
            if arr is None or arr.size == 0:
                continue
            chunk = arr[..., start:end]
            mat[s_idx, c_idx] = float(np.sqrt(np.mean(np.square(chunk, dtype=np.float64))))

    peak = float(np.max(mat))
    if peak > 1e-6:
        mat = mat / peak
    return mat


def build_context_vector(
    bpm_a: float,
    bpm_b: float,
    beatmatch_rate: float,
    can_beatmatch: bool,
    camelot_dist: float,
    harmonic_ok: bool,
    energy_a: int,
    energy_b: int,
    vox_a_ratio: float,
    vox_b_ratio: float,
    drums_a_ratio: float,
    drums_b_ratio: float,
    bass_a_ratio: float,
    bass_b_ratio: float,
    rms_ratio_b_to_a: float,
    prev_strategy: str | None = None,
) -> np.ndarray:
    """Construye el vector de contexto musical de 20 dimensiones."""
    prev_oh = [1.0 if prev_strategy == name else 0.0 for name in STRATEGY_ORDER]
    vec = [
        float(np.clip(bpm_a / 200.0, 0.0, 1.5)),
        float(np.clip(bpm_b / 200.0, 0.0, 1.5)),
        float(np.clip(beatmatch_rate, 0.5, 1.5)),
        1.0 if can_beatmatch else 0.0,
        float(np.clip(camelot_dist / 6.0, 0.0, 1.5)),
        1.0 if harmonic_ok else 0.0,
        float(np.clip(energy_a / 10.0, 0.0, 1.0)),
        float(np.clip(energy_b / 10.0, 0.0, 1.0)),
        float(np.clip(vox_a_ratio, 0.0, 1.0)),
        float(np.clip(vox_b_ratio, 0.0, 1.0)),
        float(np.clip(drums_a_ratio, 0.0, 1.0)),
        float(np.clip(drums_b_ratio, 0.0, 1.0)),
        float(np.clip(bass_a_ratio, 0.0, 1.0)),
        float(np.clip(bass_b_ratio, 0.0, 1.0)),
        float(np.clip(rms_ratio_b_to_a, 0.2, 2.5)),
        *prev_oh,
    ]
    return np.asarray(vec, dtype=np.float32)


class ResidualBlock(nn.Module):
    """Bloque residual profundo con LayerNorm y GELU."""

    def __init__(self, dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.fc2 = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.gelu(self.norm1(self.fc1(x))))
        h = self.norm2(self.fc2(h))
        return F.gelu(x + h)


class DeepDJTransitionNet(nn.Module):
    """Red neuronal profunda (~9.7M parámetros): Transformer 3 capas + ResNet 1024-dim."""

    def __init__(
        self,
        stem_dim: int = 4,
        context_dim: int = 20,
        d_model: int = 256,
        nhead: int = 8,
        num_transformer_layers: int = 3,
        hidden_dim: int = 1024,
        num_res_blocks: int = 3,
    ) -> None:
        super().__init__()
        self.stem_proj = nn.Linear(stem_dim, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, 16, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            enc_layer,
            num_layers=num_transformer_layers,
            enable_nested_tensor=False,
        )

        self.context_encoder = nn.Sequential(
            nn.Linear(context_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 512),
            nn.LayerNorm(512),
            nn.GELU(),
        )

        self.fusion = nn.Sequential(
            nn.Linear(d_model * 2 + 512, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.res_blocks = nn.ModuleList(
            [ResidualBlock(hidden_dim, dropout=0.1) for _ in range(num_res_blocks)]
        )
        self.bottleneck = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
        )

        self.strategy_head = nn.Linear(256, len(STRATEGY_ORDER))
        self.params_head = nn.Linear(256, 3)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        stem_seq: torch.Tensor,
        context: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, list[float]]:
        """Ejecuta la red completa y retorna logits, parámetros y activaciones."""
        feat, activations = self.embed(stem_seq, context)
        logits = self.strategy_head(feat)
        mix_params = torch.sigmoid(self.params_head(feat))
        return logits, mix_params, activations

    def embed(
        self,
        stem_seq: torch.Tensor,
        context: torch.Tensor,
    ) -> tuple[torch.Tensor, list[float]]:
        """Cuerpo de la red: devuelve el vector de 256 rasgos y las activaciones."""
        h_seq = self.stem_proj(stem_seq) + self.pos_emb[:, :stem_seq.size(1), :]
        h_tr = self.transformer(h_seq)
        half = h_tr.size(1) // 2
        pool_a = h_tr[:, :half, :].mean(dim=1)
        pool_b = h_tr[:, half:, :].mean(dim=1)
        h_ctx = self.context_encoder(context)

        h = self.fusion(torch.cat([pool_a, pool_b, h_ctx], dim=-1))
        activations: list[float] = [
            float(torch.tanh(h_tr.abs().mean()).item()),
            float(torch.tanh(h_ctx.abs().mean()).item()),
            float(torch.tanh(h.abs().mean()).item()),
        ]
        for block in self.res_blocks:
            h = block(h)
            activations.append(float(torch.tanh(h.abs().mean()).item()))

        feat = self.bottleneck(h)
        activations.append(float(torch.tanh(feat.abs().mean()).item()))
        return feat, activations


def _teacher_label_for_sample(
    can_beatmatch: bool,
    harmonic_ok: bool,
    vox_a: float,
    vox_b: float,
    rms_ratio: float,
    prev_strategy: str | None,
) -> tuple[int, tuple[float, float, float]]:
    """Etiqueta un ejemplo sintético con las mismas reglas que usa el mixer."""
    if not can_beatmatch:
        return STRATEGY_TO_IDX["drum_roll_cut"], (0.50, 0.45, 0.70)
    if vox_a >= 0.32 and vox_b >= 0.32 and prev_strategy != "stem_swap":
        return STRATEGY_TO_IDX["stem_swap"], (0.50, 0.65, 0.55)
    if vox_a >= 0.34 and vox_b <= 0.28 and prev_strategy != "acapella_out":
        return STRATEGY_TO_IDX["acapella_out"], (0.50, 0.68, 0.60)
    if rms_ratio > 1.12:
        return STRATEGY_TO_IDX["filter_sweep"], (0.75, 0.45, 0.90)
    swap_pt = 0.65 if harmonic_ok else 0.55
    return STRATEGY_TO_IDX["bass_swap"], (swap_pt, 0.50, 0.65)


def _generate_curriculum_dataset(
    num_samples: int = 900,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construye un dataset balanceado con matrices de stems y contexto musical."""
    rng = np.random.default_rng(seed)
    seqs = np.zeros((num_samples, 16, 4), dtype=np.float32)
    ctxs = np.zeros((num_samples, 20), dtype=np.float32)
    y_strat = np.zeros(num_samples, dtype=np.int64)
    y_params = np.zeros((num_samples, 3), dtype=np.float32)

    for i in range(num_samples):
        bpm_a = float(rng.uniform(78.0, 155.0))
        can_bm = bool(rng.random() < 0.78)
        if can_bm:
            rate = float(rng.uniform(0.945, 1.055))
            bpm_b = bpm_a / rate
        else:
            rate = 1.0
            bpm_b = float(bpm_a * rng.choice([0.75, 0.82, 1.22, 1.32]))

        cam_dist = float(rng.choice([0.0, 0.5, 1.0, 2.5, 4.0, 5.5]))
        harmonic_ok = cam_dist <= 1.0
        vox_a = float(rng.uniform(0.05, 0.62))
        vox_b = float(rng.uniform(0.05, 0.58))
        drums_a = float(rng.uniform(0.25, 0.85))
        drums_b = float(rng.uniform(0.25, 0.85))
        bass_a = float(rng.uniform(0.20, 0.80))
        bass_b = float(rng.uniform(0.20, 0.80))
        rms_ratio = float(rng.uniform(0.75, 1.35))
        energy_a = int(rng.integers(3, 10))
        energy_b = int(np.clip(round(energy_a * rms_ratio), 1, 10))
        prev_strat = str(rng.choice([*STRATEGY_ORDER, "none"]))
        prev_opt = None if prev_strat == "none" else prev_strat

        # Matrices temporales realistas (8 bloques para A, 8 bloques para B)
        seq_a = np.column_stack(
            [
                np.clip(vox_a + rng.normal(0, 0.05, 8), 0.0, 1.0),
                np.clip(drums_a + rng.normal(0, 0.05, 8), 0.0, 1.0),
                np.clip(bass_a + rng.normal(0, 0.05, 8), 0.0, 1.0),
                np.clip(0.5 + rng.normal(0, 0.08, 8), 0.0, 1.0),
            ]
        )
        seq_b = np.column_stack(
            [
                np.clip(vox_b + rng.normal(0, 0.05, 8), 0.0, 1.0),
                np.clip(drums_b + rng.normal(0, 0.05, 8), 0.0, 1.0),
                np.clip(bass_b + rng.normal(0, 0.05, 8), 0.0, 1.0),
                np.clip(0.5 + rng.normal(0, 0.08, 8), 0.0, 1.0),
            ]
        )
        seqs[i, :8] = seq_a
        seqs[i, 8:] = seq_b

        ctxs[i] = build_context_vector(
            bpm_a=bpm_a,
            bpm_b=bpm_b,
            beatmatch_rate=rate,
            can_beatmatch=can_bm,
            camelot_dist=cam_dist,
            harmonic_ok=harmonic_ok,
            energy_a=energy_a,
            energy_b=energy_b,
            vox_a_ratio=vox_a,
            vox_b_ratio=vox_b,
            drums_a_ratio=drums_a,
            drums_b_ratio=drums_b,
            bass_a_ratio=bass_a,
            bass_b_ratio=bass_b,
            rms_ratio_b_to_a=rms_ratio,
            prev_strategy=prev_opt,
        )

        label, (swap_pt, duck, filt) = _teacher_label_for_sample(
            can_bm, harmonic_ok, vox_a, vox_b, rms_ratio, prev_opt
        )
        y_strat[i] = label
        # Normalizar parámetros objetivo a [0, 1]
        y_params[i] = [
            (swap_pt - 0.42) / 0.36,
            (duck - 0.25) / 0.47,
            (filt - 0.35) / 0.65,
        ]

    return (
        torch.from_numpy(seqs),
        torch.from_numpy(ctxs),
        torch.from_numpy(y_strat),
        torch.from_numpy(y_params),
    )


class DJBrainService:
    """Gestiona entrenamiento, persistencia e inferencia de DeepDJTransitionNet."""

    def __init__(self, weights_path: Path | str = DEFAULT_BRAIN_WEIGHTS_PATH) -> None:
        self.weights_path = Path(weights_path)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = DeepDJTransitionNet().to(self.device)
        self._is_trained = False
        # Huella de los pesos en memoria: el informe real solo vale para ellos.
        self._fingerprint: str | None = None
        self.last_prediction: DJBrainPrediction | None = None

        if self.weights_path.is_file():
            try:
                state = torch.load(self.weights_path, map_location=self.device, weights_only=True)
                # Los checkpoints antiguos traen una cabeza de reward que ya no existe.
                state = {k: v for k, v in state.items() if not k.startswith("reward_head.")}
                self.model.load_state_dict(state)
                self.model.eval()
                self._is_trained = True
                self._refresh_fingerprint()
            except Exception as exc:
                logger.warning(
                    "No se pudo cargar %s (%s); la red queda sin entrenar.",
                    self.weights_path,
                    exc,
                )

    @property
    def is_trained(self) -> bool:
        return self._is_trained

    @property
    def metadata_path(self) -> Path:
        """Informe del último entrenamiento con transiciones reales (junto a los pesos)."""
        return self.weights_path.with_suffix(".json")

    def weights_fingerprint(self) -> str:
        """SHA-256 de los pesos que tiene cargados la red en memoria."""
        digest = hashlib.sha256()
        for name, tensor in sorted(self.model.state_dict().items()):
            digest.update(name.encode("utf-8"))
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        return digest.hexdigest()

    def _refresh_fingerprint(self) -> None:
        self._fingerprint = self.weights_fingerprint()

    def begin_weights_change(self) -> None:
        """Marca que los pesos en memoria van a cambiar: hasta guardar el nuevo
        informe, ningún informe en disco vale para ellos."""
        self._fingerprint = None

    def _real_training_meta(self) -> dict[str, Any]:
        """Informe real vigente, o {} si no hay, está dañado, usa otras métricas o
        se hizo con otros pesos (por ejemplo, otro proceso reentrenó la red)."""
        if not self._is_trained or self._fingerprint is None:
            return {}
        if not self.metadata_path.is_file():
            return {}
        try:
            meta = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        if not isinstance(meta, dict):
            return {}
        if meta.get("quality_metrics_version") != QUALITY_METRICS_VERSION:
            return {}
        # Un análisis nuevo cambia compases y cues: lo medido con el anterior no vale.
        if meta.get("analysis_version", 1) != ANALYSIS_VERSION:
            return {}
        if meta.get("weights_sha256") != self._fingerprint:
            return {}
        return meta

    @property
    def validated(self) -> bool:
        """True si la red ganó a las reglas en pares reales que no vio al entrenar.

        La validación solo vale con las métricas con que se midió: si cambió
        `QUALITY_METRICS_VERSION` o `ANALYSIS_VERSION`, hay que volver a ejecutar
        `train-brain`.
        """
        return bool(self._real_training_meta().get("validated", False))

    @property
    def params_validated(self) -> bool:
        """True si sus parámetros (swap, ducking, filtro) sonaron mejor que los de
        por defecto en pares reales. Es independiente de `validated`."""
        return bool(self._real_training_meta().get("params_validated", False))

    def save_real_training(self, report: dict[str, object]) -> None:
        """Guarda pesos e informe tras ajustar la red con transiciones reales.

        El informe lleva la huella de estos pesos; sin ella no valida a ningunos.
        """
        self.weights_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), self.weights_path)
        fingerprint = self.weights_fingerprint()
        meta = dict(report, weights_sha256=fingerprint)
        self.metadata_path.write_text(
            json.dumps(meta, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
        )
        self._is_trained = True
        self._fingerprint = fingerprint

    @property
    def param_count(self) -> int:
        return self.model.count_parameters()

    def train_curriculum(
        self,
        epochs: int = 12,
        num_samples: int = 960,
        batch_size: int = 64,
        lr: float = 4e-4,
        seed: int = 42,
    ) -> TrainingReport:
        """Entrena la red desde cero con `seed` fija y guarda el checkpoint `.pt`.

        Con la misma semilla el resultado es reproducible: los pesos iniciales,
        los datos sintéticos y el orden de los lotes salen de ella.
        """
        torch.manual_seed(seed)
        # Desde aquí los pesos en memoria no son los del informe ni están entrenados.
        self.begin_weights_change()
        self._is_trained = False
        self.model = DeepDJTransitionNet().to(self.device)
        generator = torch.Generator(device=self.device).manual_seed(seed)
        seqs, ctxs, y_strat, y_params = _generate_curriculum_dataset(
            num_samples=num_samples, seed=seed
        )
        split = int(num_samples * 0.85)
        tr_seq, val_seq = seqs[:split].to(self.device), seqs[split:].to(self.device)
        tr_ctx, val_ctx = ctxs[:split].to(self.device), ctxs[split:].to(self.device)
        tr_st, val_st = y_strat[:split].to(self.device), y_strat[split:].to(self.device)
        tr_pm = y_params[:split].to(self.device)

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

        self.model.train()
        last_loss = 0.0
        for _ in range(epochs):
            perm = torch.randperm(split, device=self.device, generator=generator)
            epoch_loss = 0.0
            batches = 0
            for start in range(0, split, batch_size):
                idx = perm[start:start + batch_size]
                optimizer.zero_grad()
                logits, pred_p, _ = self.model(tr_seq[idx], tr_ctx[idx])
                loss = F.cross_entropy(logits, tr_st[idx]) + 0.5 * F.mse_loss(
                    pred_p, tr_pm[idx]
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                epoch_loss += float(loss.item())
                batches += 1
            scheduler.step()
            last_loss = epoch_loss / max(1, batches)

        self.model.eval()
        with torch.no_grad():
            val_logits, _, _ = self.model(val_seq, val_ctx)
            preds = val_logits.argmax(dim=-1)
            val_acc = float((preds == val_st).float().mean().item())

        self.weights_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), self.weights_path)
        # Los pesos sintéticos sustituyen a los validados: su informe ya no vale.
        self.metadata_path.unlink(missing_ok=True)
        self._is_trained = True
        self._refresh_fingerprint()

        return TrainingReport(
            epochs=epochs,
            train_loss=round(last_loss, 4),
            val_accuracy=round(val_acc, 4),
            param_count=self.param_count,
            weights_path=self.weights_path,
        )

    def predict(
        self,
        stems_a_mat: np.ndarray,
        stems_b_mat: np.ndarray,
        context_vec: np.ndarray,
    ) -> DJBrainPrediction | None:
        """Devuelve la sugerencia de la red, o None si no hay pesos entrenados.

        Nunca entrena por su cuenta: entrenar es una acción explícita
        (`train_curriculum`), para que un render no se bloquee ni cambie
        según exista o no el archivo de pesos.
        """
        if not self._is_trained:
            return None
        seq = np.concatenate([stems_a_mat, stems_b_mat], axis=0)[None, :, :]
        seq_t = torch.from_numpy(seq.astype(np.float32)).to(self.device)
        ctx_t = torch.from_numpy(context_vec[None, :].astype(np.float32)).to(self.device)

        self.model.eval()
        with torch.no_grad():
            logits, raw_params, acts = self.model(seq_t, ctx_t)
            probs_arr = F.softmax(logits[0], dim=-1).cpu().numpy()
            p = raw_params[0].cpu().numpy()

        best_idx = int(np.argmax(probs_arr))
        probs = {name: round(float(probs_arr[i]), 4) for i, name in enumerate(STRATEGY_ORDER)}
        pred = DJBrainPrediction(
            strategy_name=STRATEGY_ORDER[best_idx],
            probabilities=probs,
            swap_point=round(float(0.42 + p[0] * 0.36), 3),
            ducking_depth=round(float(0.25 + p[1] * 0.47), 3),
            filter_intensity=round(float(0.35 + p[2] * 0.65), 3),
            layer_activations=[round(a, 4) for a in acts],
        )
        self.last_prediction = pred
        return pred


def verify_neural_networks(
    weights_path: Path | str = DEFAULT_BRAIN_WEIGHTS_PATH,
    demucs_model: str = DEFAULT_DEMUCS_MODEL,
) -> NeuralVerificationReport:
    """Comprueba construcción real, conteo de parámetros y flujo de gradientes de ambas redes."""
    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    net = DeepDJTransitionNet()
    dj_params = net.count_parameters()
    dj_layers = sum(
        1 for m in net.modules() if isinstance(m, (nn.Linear, nn.TransformerEncoderLayer))
    )

    dj_ok = False
    grad_ok = False
    try:
        dummy_seq = torch.randn(2, 16, 4)
        dummy_ctx = torch.randn(2, 20)
        logits, params, _ = net(dummy_seq, dummy_ctx)
        loss = logits.sum() + params.sum()
        loss.backward()
        grad_ok = all(
            p.grad is not None and torch.isfinite(p.grad).all().item()
            for p in net.parameters()
            if p.requires_grad
        )
        dj_ok = logits.shape == (2, len(STRATEGY_ORDER)) and params.shape == (2, 3)
    except Exception as exc:
        logger.exception("Fallo verificando DeepDJTransitionNet: %s", exc)

    demucs_ok = False
    demucs_params = 0
    try:
        from demucs.pretrained import get_model

        d_model = get_model(demucs_model)
        demucs_params = sum(p.numel() for p in d_model.parameters())
        demucs_ok = demucs_params > 0
    except Exception as exc:
        logger.warning("Verificación Demucs (%s): %s", demucs_model, exc)

    ckpt_exists = Path(weights_path).is_file()
    summary = (
        f"DeepDJNet: {'OK' if dj_ok and grad_ok else 'ERROR'} "
        f"({dj_params:,} params, {dj_layers} capas) | "
        f"Demucs '{demucs_model}': {'OK' if demucs_ok else 'NO CARGADO'} "
        f"({demucs_params:,} params) en {device_str.upper()}"
    )
    return NeuralVerificationReport(
        dj_net_ok=dj_ok,
        dj_net_params=dj_params,
        dj_net_layers=dj_layers,
        dj_net_grad_ok=grad_ok,
        dj_net_checkpoint_exists=ckpt_exists,
        demucs_ok=demucs_ok,
        demucs_model=demucs_model,
        demucs_params=demucs_params,
        device=device_str,
        summary=summary,
    )

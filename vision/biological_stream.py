"""Clean biological visual stream helper wiring connectome weights + native fields + causal KC adaptation.

Provides a standalone, strictly causal helper (`BiologicalVisualStream`) for
future end-to-end integration without modifying legacy `behavior/stream.py`.
Supports:
  - Validated connectome weights (`results/visual-connectome-002` primary,
    `results/visual-connectome-001` fallback)
  - Native visual-field pooling (`vision.registration.sample_fields`) or disk
    pooling fallback
  - Unsigned, GABA-signed, or full NT-signed VPN/LVIN -> KC contacts
  - Causal APL lateral inhibition + per-KC spike-frequency adaptation
    (`synapses.kc_adaptation.adapt_kcs`)
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from synapses.kc_adaptation import DEFAULT_PARAMS as DEFAULT_ADAPTATION_PARAMS, adapt_kcs
from .frontend import CHANNELS
from .full_connectome_projection import signed_kc_weights
from .projection import normalize
from .registration import CACHE, REFERENCE, sample_fields
from .visual_fields import indexed, reconstruct, tables

CONNECTOME_V2 = Path("results/visual-connectome-002/weights.npz")
CONNECTOME_V1 = Path("results/visual-connectome-001/weights.npz")


@dataclass(frozen=True)
class ConnectomeBundle:
    """Immutable biological projection parameters for FlyVis -> VPN -> KC."""

    source_name: str
    types: tuple
    pooling: np.ndarray          # (721, N_vpn)
    channel_weights: np.ndarray  # (C, N_vpn)
    direct: np.ndarray           # (N_vpn, N_src)
    relay: np.ndarray            # (N_vpn, N_src)
    kc_weights: np.ndarray       # (N_src, N_kc)
    source_signs: np.ndarray     # (N_src,)
    vpn_ids: tuple
    kc_ids: tuple
    matched_fields: int
    field_mode: str
    signed_flyvis: bool
    kc_sign_mode: str


def _resolve_pooling(saved, *, use_native_fields=True, cache=CACHE):
    disk = np.asarray(saved["pooling"], dtype=np.float64)
    if use_native_fields and (cache / "bank.csv").exists() and (cache / "lobula_eye_map.csv").exists():
        data = tables(cache, False)
        _, _, fields, _ = reconstruct(cache)
        plane = np.array([[-float(r["Moll_x"]), float(r["Moll_y"])] for r in data["lobula_eye_map"]])
        d_moll = np.linalg.norm(plane[:, None] - plane[None], axis=2)
        np.fill_diagonal(d_moll, np.inf)
        spacing = float(np.median(d_moll.min(1)))
        convert = {s: r["updated_id"] for s, r in indexed(data["bank"], "vpn").items()}
        native, _, _ = sample_fields(plane, spacing, fields, saved["vpn_ids"], convert)
        common = (native.sum(0) > 0) & (disk.sum(0) > 0)
        return (native * common[None, :]).astype(np.float64), int(common.sum()), "native_matched"
    active = int((disk.sum(0) > 0).sum())
    return disk, active, "disk"


def load_connectome_bundle(
    prefer="visual-connectome-002",
    *,
    signed_flyvis=True,
    kc_sign_mode="nt",
    use_native_fields=True,
    v2_path=CONNECTOME_V2,
    v1_path=CONNECTOME_V1,
    cache=CACHE,
    reference=REFERENCE,
):
    """Load validated connectome weights (v2 direct 1-hop or v1 2-hop fallback) + pooling."""
    if kc_sign_mode not in ("unsigned", "gaba", "nt"):
        raise ValueError(f"Unknown kc_sign_mode {kc_sign_mode!r}; expected 'unsigned', 'gaba', or 'nt'")

    with np.load(reference) as f:
        saved = {k: f[k] for k in f if "response" not in k}

    pooling, matched_fields, field_mode = _resolve_pooling(
        saved, use_native_fields=use_native_fields, cache=cache
    )
    direct = np.asarray(saved["direct"], dtype=np.float64)
    relay = np.asarray(saved["relay"], dtype=np.float64)
    contacts = np.asarray(saved["contacts"], dtype=np.float64)
    vpn_ids = tuple(str(s) for s in saved["vpn_ids"])
    kc_ids = tuple(str(s) for s in saved["kc_ids"])

    use_v2 = (prefer == "visual-connectome-002" and Path(v2_path).exists()) or (
        prefer != "visual-connectome-001" and Path(v2_path).exists()
    )
    if use_v2:
        with np.load(v2_path) as w:
            types = tuple(str(t) for t in w["types"])
            ch_w = np.asarray(w["direct_signed" if signed_flyvis else "direct_unsigned"], dtype=np.float64)
            if kc_sign_mode == "nt":
                source_signs = np.asarray(w["source_nt_signs"], dtype=np.float64)
            elif kc_sign_mode == "gaba":
                source_signs = np.asarray(w["source_gaba_signs"], dtype=np.float64)
            else:
                source_signs = np.ones(contacts.shape[0], dtype=np.float64)
        source_name = "visual-connectome-002"
    elif Path(v1_path).exists():
        with np.load(v1_path) as w:
            types = tuple(CHANNELS)
            ch_w = np.asarray(w["twohop_signed" if signed_flyvis else "twohop_unsigned"], dtype=np.float64)
        source_signs = np.ones(contacts.shape[0], dtype=np.float64)
        source_name = "visual-connectome-001"
    else:
        raise FileNotFoundError(
            f"Neither {v2_path} nor {v1_path} exists. Run vision.full_connectome_projection first."
        )

    if kc_sign_mode == "unsigned" or source_name == "visual-connectome-001":
        kc_w = normalize(np.sqrt(contacts))
    else:
        kc_w = signed_kc_weights(contacts, source_signs)

    return ConnectomeBundle(
        source_name=source_name,
        types=types,
        pooling=pooling,
        channel_weights=ch_w,
        direct=direct,
        relay=relay,
        kc_weights=kc_w,
        source_signs=source_signs,
        vpn_ids=vpn_ids,
        kc_ids=kc_ids,
        matched_fields=matched_fields,
        field_mode=field_mode,
        signed_flyvis=bool(signed_flyvis),
        kc_sign_mode=kc_sign_mode if source_name == "visual-connectome-002" else "unsigned",
    )


class BiologicalVisualStream:
    """Strictly causal FlyVis -> Connectome VPN -> NT-signed KC -> APL/SFA stream."""

    def __init__(
        self,
        bundle: ConnectomeBundle,
        *,
        apply_adaptation=True,
        adaptation_params=None,
    ):
        self.bundle = bundle
        self.apply_adaptation = bool(apply_adaptation)
        self.adaptation_params = dict(DEFAULT_ADAPTATION_PARAMS)
        if adaptation_params:
            self.adaptation_params.update(adaptation_params)
        self._route = self.bundle.direct + self.bundle.relay
        self._flyvis_ctx = None

    @classmethod
    def from_archives(
        cls,
        prefer="visual-connectome-002",
        *,
        signed_flyvis=True,
        kc_sign_mode="nt",
        use_native_fields=True,
        apply_adaptation=True,
        adaptation_params=None,
        **loader_kwargs,
    ):
        bundle = load_connectome_bundle(
            prefer=prefer,
            signed_flyvis=signed_flyvis,
            kc_sign_mode=kc_sign_mode,
            use_native_fields=use_native_fields,
            **loader_kwargs,
        )
        return cls(
            bundle,
            apply_adaptation=apply_adaptation,
            adaptation_params=adaptation_params,
        )

    def project_deviations(self, deviations, *, return_intermediates=False):
        """Project (T, C, 721) FlyVis activity deviations causally to (T, N_KC) responses."""
        x = np.asarray(deviations, dtype=np.float64)
        expected_c = len(self.bundle.types)
        expected_r = self.bundle.pooling.shape[0]
        if x.ndim != 3 or x.shape[0] == 0 or x.shape[1] != expected_c or x.shape[2] != expected_r:
            raise ValueError(
                f"Expected (T, {expected_c}, {expected_r}) non-empty array, got {x.shape}"
            )
        if not np.isfinite(x).all():
            raise ValueError("deviations must be finite")

        pooled = x @ self.bundle.pooling
        vpn = np.maximum(0.0, np.einsum("tcv,cv->tv", pooled, self.bundle.channel_weights))
        drive = vpn @ self._route
        kc_raw = drive @ self.bundle.kc_weights
        kc_rect = np.maximum(kc_raw - 0.5 * kc_raw.mean(axis=1, keepdims=True), 0.0)
        kc = adapt_kcs(kc_rect, **self.adaptation_params) if self.apply_adaptation else kc_rect

        if return_intermediates:
            return dict(vpn=vpn, drive=drive, kc_raw=kc_raw, kc_rect=kc_rect, kc=kc)
        return kc

    def _init_flyvis(self):
        if self._flyvis_ctx is not None:
            return self._flyvis_ctx
        import torch
        from .frontend import load_network
        import flyvis
        from flyvis.datasets.rendering.eye import BoxEye

        net = load_network()
        eye = BoxEye(extent=15, kernel_size=13)
        nodes = net.connectome.nodes
        names = nodes.type[:].astype(str)
        u, v = nodes.u[:], nodes.v[:]
        uv = [(i, j) for i in range(-15, 16)
              for j in range(max(-15, -15 - i), min(15, 15 - i) + 1)]
        indexes = []
        for name in self.bundle.types:
            lookup = {(u[k], v[k]): k for k in np.flatnonzero(names == name)}
            indexes.append([lookup[point] for point in uv])
        type_index = torch.tensor(indexes, dtype=torch.long, device=flyvis.device)

        dt = 0.005
        with torch.no_grad():
            steady = net.steady_state(1.0, dt, 1)
            blank_frames = np.full((41, 416, 416), 0.5, dtype=np.float32)
            blank_eye = eye(torch.as_tensor(blank_frames, dtype=torch.float32, device=flyvis.device)[None])
            blank_states = net.simulate(blank_eye, dt, initial_state=steady, as_states=True)
            blank = blank_states[-1].nodes.activity[0, type_index].cpu().numpy()

        self._flyvis_ctx = (net, eye, type_index, steady, blank, flyvis.device)
        return self._flyvis_ctx

    def run_movies(self, frames, *, dt=0.005, return_intermediates=False):
        """Run a (T, 416, 416) grayscale movie causally through FlyVis -> VPN -> KC."""
        import torch

        arr = np.asarray(frames, dtype=np.float32)
        if arr.ndim != 3 or arr.shape[1:] != (416, 416) or len(arr) == 0:
            raise ValueError("Expected non-empty (T, 416, 416) grayscale movie")
        if not (np.isfinite(arr).all() and arr.min() >= 0.0 and arr.max() <= 1.0):
            raise ValueError("Expected finite luminance in [0, 1]")

        net, eye, type_index, steady, blank, device = self._init_flyvis()
        with torch.no_grad():
            x = torch.as_tensor(arr, dtype=torch.float32, device=device)
            eye_out = eye(x[None])
            states = net.simulate(eye_out, dt, initial_state=steady, as_states=True)
            act = torch.stack([s.nodes.activity[0, type_index] for s in states]).cpu().numpy()
        deviations = act - blank[None, :, :]
        return self.project_deviations(deviations, return_intermediates=return_intermediates)

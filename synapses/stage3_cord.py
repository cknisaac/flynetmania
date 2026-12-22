"""Opt-in full 23,665-cell VFB MANC cord. One synchronous COBA update per ms.

Resolves:
  - Full-graph (23,665-cell) 1-hop & 2-hop selective premotor IN pool discovery
    with per-leg EM synapse normalization (eliminating cross-leg premotor leaks).
  - Inclusion of Ti_pt_dep alongside Ti_flex and distributed multi-MN fast units.
  - Flexion-coded FeCO (claw/hook/club) + CS mechanosensory channels with strict
    5 ms causal sensory delay (0 Hz sensory firing at motionless rest).
  - Physiological ~10 Hz tonic Ti_ext resting antagonist tone (anti-phase init).
  - Zero-allocation buffers, sparse indexed pathway/readout, fast active-column
    CPU SpMV (exact parity with CUDA CSR), lazy ascending dict, and step_5ms().
"""
from __future__ import annotations

import numpy as np
from numba import njit
import torch
from scipy.sparse import csr_matrix

from .manc_v12_vnc import (MANC_DN_SPECS, PLAYING_DN_INDICES, _classify_mn,
                           _get_nt_info, _parse_manc_id, load_manc_v12_connectome)
from .stage3_data import ROOT, census, verify_edges
from .stage3_legs import SixLegs

LEGS = ("T1_L", "T2_L", "T1_R", "T2_R", "T3_L", "T3_R")
# L/R giant fibers, antennal grooming DNs, steering DNa02.
WORLD_IDS = (10002, 10000, 24753, 152849, 10126, 10118)

NECK_DELAY_MS = 5
SENS_DELAY_MS = 5

# Subtype sensory tuning: (0=FeCO_claw, 1=FeCO_hook, 2=FeCO_club, 3=CS_load)
SN_THRESH = np.array([0.008, 1.15, 0.35, 0.05], dtype=np.float64)
SN_SAT = np.array([0.25, 8.0, 2.0, 4.0], dtype=np.float64)
SN_MAX_HZ = np.array([120.0, 140.0, 100.0, 140.0], dtype=np.float64)

# Physiological tonic Ti_ext membrane parameters (~9.94 Hz resting tone)
TI_EXT_CAP_PF = 25.0
TI_EXT_VTH_MV = -45.0
TI_EXT_G_TONIC_NS = 0.226


@njit(cache=True)
def _spmv_active_columns(active_src, out_indptr, out_dst, out_val, out_is_inh, exc_out, inh_out):
    """Exact sparse outgoing-edge accumulation for active spiking sources (CPU fast path)."""
    exc_out[:] = 0.0
    inh_out[:] = 0.0
    n_act = active_src.shape[0]
    for a in range(n_act):
        u = active_src[a]
        start = out_indptr[u]
        stop = out_indptr[u + 1]
        if out_is_inh[u]:
            for e in range(start, stop):
                inh_out[out_dst[e]] += out_val[e]
        else:
            for e in range(start, stop):
                exc_out[out_dst[e]] += out_val[e]


def load_graph():
    nodes = census()
    with np.load(ROOT / "graph.npz") as data:
        edges = data["edges"]
        if (not np.array_equal(data["ids"], [n["sf"] for n in nodes])
                or edges.shape != (3105275, 3) or edges[:, 2].sum() != 28734247
                or edges.min() < 0 or edges[:, :2].max() >= len(nodes)
                or edges[:, 2].min() == 0):
            raise ValueError("MANC export mismatch")
    verify_edges(edges)
    return nodes, edges


def _sn_subtype(node) -> int | None:
    cls = " | ".join(node["classes"]).lower()
    if "femoral chordotonal" in cls:
        if "claw" in cls:
            return 0
        if "hook" in cls:
            return 1
        if "club" in cls:
            return 2
        return 0
    if "campaniform" in cls:
        return 3
    return None


def anatomy(nodes):
    by_id = {_parse_manc_id(n["label"]): i for i, n in enumerate(nodes)}
    if len(by_id) != len(nodes) or min(by_id) <= 0:
        raise ValueError("Ambiguous body IDs")
    for name, sf, body, label, _, _ in MANC_DN_SPECS:
        n = nodes[by_id[body]]
        if (n["sf"] != sf or n["label"].split()[0] != label
                or name.split("_")[0] not in str(n["classes"])):
            raise ValueError(name)
    groups = [[] for _ in range(12)]
    senses = []
    for i, node in enumerate(nodes):
        leg, muscle, _ = _classify_mn(node)
        if leg not in LEGS:
            continue
        k = LEGS.index(leg)
        if node["label"].startswith("MN"):
            if muscle in ("Ti_flex", "Ti_pt_dep"):
                groups[2 * k].append(i)
            elif muscle == "Ti_ext":
                groups[2 * k + 1].append(i)
        if node["label"].startswith("SN") or "Sensory_neuron" in node["node_labels"]:
            if _sn_subtype(node) is not None:
                senses.append((i, k))
    # Sort each MN pool by upstream synapse count. Assign a distributed fast
    # cohort (top ~25%, min 2 for flexors, 1 of 2 for extensors) so no single
    # stray MN dominates leg force while preserving slow-vs-fast recruitment.
    units = np.zeros((24, len(nodes)), np.float32)
    for j, pool in enumerate(groups):
        if len(pool) < 2:
            raise ValueError("Missing antagonist pool")
        pool.sort(key=lambda idx: nodes[idx]["total_upstream"])
        n_fast = max(2, len(pool) // 4) if (j % 2 == 0 and len(pool) >= 4) else 1
        units[2 * j, pool[:-n_fast]] = 1.0
        units[2 * j + 1, pool[-n_fast:]] = 1.0
    return by_id, units, np.array(senses, dtype=np.int64).T


def neck(by_id, n, nodes=None, edges=None):
    """Discover leg-selective premotor IN pools directly across the full 23,665-cell MANC graph.

    Filters every candidate VNC interneuron across ALL 23,665 neurons using both
    1-hop (IN -> MN) agonist/antagonist selectivity and 2-hop (IN -> IN -> MN)
    cross-leg excitation screening, with per-leg EM synapse normalization.
    """
    if nodes is None or edges is None:
        nodes, edges = load_graph()
    signs = np.array([_get_nt_info(node)[0] for node in nodes], dtype=np.int8)
    is_in = np.array([x["label"].startswith("IN") for x in nodes], dtype=bool)
    is_mn = np.array([x["label"].startswith("MN") for x in nodes], dtype=bool)
    in_idxs = np.flatnonzero(is_in)

    mn_flex = np.zeros((n, 4), dtype=np.float64)
    mn_ext = np.zeros((n, 4), dtype=np.float64)
    for i, node in enumerate(nodes):
        if not is_mn[i]:
            continue
        leg, muscle, _ = _classify_mn(node)
        if leg in LEGS[:4]:
            k = LEGS.index(leg)
            if muscle in ("Ti_flex", "Ti_pt_dep"):
                mn_flex[i, k] = 1.0
            elif muscle == "Ti_ext":
                mn_ext[i, k] = 1.0

    src, dst, w = edges.T
    m_exc = signs[src] > 0
    m_inh = signs[src] < 0
    a_exc = csr_matrix((w[m_exc].astype(np.float64), (src[m_exc], dst[m_exc])), shape=(n, n))
    a_inh = csr_matrix((w[m_inh].astype(np.float64), (src[m_inh], dst[m_inh])), shape=(n, n))

    # 1-hop IN -> MN EM synapse counts
    h1_exc_flex = a_exc @ mn_flex
    h1_exc_ext = a_exc @ mn_ext
    h1_inh_flex = a_inh @ mn_flex
    h1_inh_ext = a_inh @ mn_ext

    # 2-hop excitatory IN -> IN -> MN pathway strength across all 23,665 neurons
    in_col = is_in.astype(np.float64)[:, None]
    h2_exc_flex = a_exc @ (h1_exc_flex * in_col)
    h2_exc_ext = a_exc @ (h1_exc_ext * in_col)

    def _select_pool(h1_same, h1_opp, *, min_syn, min_sel, opp_ratio, max_k,
                     h2_kind=None, h2_other_sum_cap=1500.0, h2_other_max_cap=1000.0):
        pools = []
        syn_sums = np.zeros(4, dtype=np.float64)
        tot_same = h1_same[in_idxs].sum(axis=1) + 1e-9
        tot_opp = h1_opp[in_idxs].sum(axis=1)
        for k in range(4):
            same_k = h1_same[in_idxs, k]
            ok = (same_k >= min_syn) & (same_k / tot_same >= min_sel) & (same_k >= opp_ratio * tot_opp)
            if h2_kind is not None:
                other = [j for j in range(4) if j != k]
                h2_of = h2_exc_flex[in_idxs][:, other]
                ok &= (h2_of.sum(axis=1) <= h2_other_sum_cap) & (h2_of.max(axis=1) <= h2_other_max_cap)
                if h2_kind == "ext":
                    # Extensor INs must not strongly recruit flexors on own or other legs in 2 hops
                    ok &= (h2_exc_flex[in_idxs, k] <= 1.2 * h2_exc_ext[in_idxs, k])
                elif h2_kind == "flex":
                    # Flexor INs must not strongly recruit other legs' extensors in 2 hops
                    h2_oe = h2_exc_ext[in_idxs][:, other]
                    ok &= (h2_oe.sum(axis=1) <= 2500.0)
            sel = in_idxs[ok]
            if len(sel) == 0:
                raise ValueError(f"Empty full-graph premotor pool ({h2_kind}) for leg {LEGS[k]}")
            sel = sel[np.argsort(-h1_same[sel, k])][:max_k]
            pools.append(sel)
            syn_sums[k] = float(h1_same[sel, k].sum())
        med = float(np.median(syn_sums))
        scales = np.clip(np.sqrt(med / np.maximum(syn_sums, 1.0)), 0.65, 2.0)
        return pools, scales

    flex_pools, flex_scale = _select_pool(
        h1_exc_flex, h1_exc_ext, min_syn=15.0, min_sel=0.90, opp_ratio=4.0,
        max_k=14, h2_kind="flex", h2_other_sum_cap=1500.0, h2_other_max_cap=1000.0,
    )
    ext_pools, ext_scale = _select_pool(
        h1_exc_ext, h1_exc_flex, min_syn=10.0, min_sel=0.90, opp_ratio=2.0,
        max_k=10, h2_kind="ext", h2_other_sum_cap=1500.0, h2_other_max_cap=800.0,
    )
    inh_flex_pools, inh_flex_scale = _select_pool(
        h1_inh_flex, h1_inh_ext, min_syn=15.0, min_sel=0.90, opp_ratio=2.0,
        max_k=16, h2_kind=None,
    )
    inh_ext_pools, inh_ext_scale = _select_pool(
        h1_inh_ext, h1_inh_flex, min_syn=10.0, min_sel=0.90, opp_ratio=2.0,
        max_k=14, h2_kind=None,
    )

    out = np.zeros((12, n), np.float32)
    for k in range(4):
        # Playing DN k -> leg-k selective flexor premotor INs
        out[k, flex_pools[k]] = 4.2 * flex_scale[k]
        # Hold DN k -> leg-k selective flexor premotor INs + reciprocal ext inhibition
        # (2.0 flex matches Wave 2 C7; 2.0 inh_ext silences ~10 Hz tonic Ti_ext during 37 Hz holds)
        out[4 + k, flex_pools[k]] = 2.0 * flex_scale[k]
        out[4 + k, inh_ext_pools[k]] = 2.0 * inh_ext_scale[k]
        # Extensor DN k -> leg-k selective extensor premotor INs + reciprocal flex inhibition
        out[8 + k, ext_pools[k]] = 22.0 * ext_scale[k]
        out[8 + k, inh_flex_pools[k]] = 18.0 * inh_flex_scale[k]

    conn = load_manc_v12_connectome()
    an_ids = conn["node_manc_ids"][int(conn["an_start"]):].astype(np.int64, copy=True)
    return out, an_ids


class Cord:
    def __init__(self, device="cuda", *, modeled_neck=True, feedback=True):
        nodes, edges = load_graph()
        n = len(nodes)
        self.n_nodes = n
        by_id, units, (sn, leg) = anatomy(nodes)
        pathway, self.an_ids = neck(by_id, n, nodes=nodes, edges=edges)
        self.device = device
        self._is_cpu = torch.device(device).type == "cpu"
        tensor = lambda a: torch.as_tensor(a, device=device)
        self.feedback = feedback
        self._pathway_np = pathway if modeled_neck else np.zeros_like(pathway)
        self.pathway = tensor(self._pathway_np)
        # Precomputed sparse pathway representation for zero-overhead 1 ms injection
        self._pw_targets = []
        self._pw_weights = []
        for ch in range(12):
            nz = np.flatnonzero(self._pathway_np[ch])
            self._pw_targets.append(tensor(nz.astype(np.int64)))
            self._pw_weights.append(tensor(self._pathway_np[ch, nz].astype(np.float32)))

        self.inputs = tensor([by_id[MANC_DN_SPECS[k][2]] for k in PLAYING_DN_INDICES]
                             + [by_id[b] for b in WORLD_IDS])
        self._play_idx = self.inputs[:4]
        self._world_idx = self.inputs[4:]
        self.an = tensor([by_id[int(b)] for b in self.an_ids])
        self.sn = tensor(sn)
        self.leg = np.asarray(leg, dtype=np.int64)
        self.sn_sub = np.array([_sn_subtype(nodes[int(idx)]) for idx in sn], dtype=np.int64)
        self._sn_thresh = SN_THRESH[self.sn_sub]
        self._sn_inv_sat = 1.0 / SN_SAT[self.sn_sub]
        self._sn_max_dt = SN_MAX_HZ[self.sn_sub] * 0.001

        self.units = tensor(units)
        # Compact MN + AN readout index vectors (replaces dense (24, 23665) matmul)
        mn_u, mn_i = np.nonzero(units)
        self._mn_unit = mn_u.astype(np.int64)
        self._n_mn_readout = len(mn_i)
        self._readout_idx = tensor(np.concatenate((mn_i, [by_id[int(b)] for b in self.an_ids])).astype(np.int64))
        self.legs = SixLegs()

        signs = np.array([_get_nt_info(node)[0] for node in nodes], dtype=np.int8)
        dn = np.array([x["label"].startswith("DN") for x in nodes], dtype=bool)
        sensory = np.array(["Sensory_neuron" in x["node_labels"] for x in nodes], dtype=bool)
        src, dst, weight = edges.T
        # Only nonnegative conductances. Unknown outputs remain structurally
        # present, but silent. Inhibitory glutamate is a CNS approximation.
        gain = np.where(signs < 0, .042, np.where(dn, .010, np.where(sensory, .003, .0014)))
        gain[signs == 0] = 0.0
        self.silent_edges = int((signs[src] == 0).sum())
        interneuron = np.array([x["label"].startswith("IN") for x in nodes], dtype=bool)
        motor = np.array([x["label"].startswith("MN") for x in nodes], dtype=bool)
        conductance = gain[src]
        premotor = interneuron[src] & motor[dst]
        conductance[premotor & (signs[src] > 0)] = .060
        conductance[premotor & (signs[src] < 0)] = .030
        edge_g = (conductance * weight).astype(np.float32)

        matrix = csr_matrix((edge_g, (dst + n * (signs[src] < 0), src)), shape=(2 * n, n))
        self.graph = torch.sparse_csr_tensor(
            tensor(matrix.indptr), tensor(matrix.indices),
            tensor(matrix.data), size=matrix.shape, device=device,
        )
        # Fast CPU outgoing-CSR layout for exact active-column SpMV
        if self._is_cpu:
            nz_e = edge_g > 0.0
            out_csr = csr_matrix((edge_g[nz_e], (src[nz_e], dst[nz_e])), shape=(n, n))
            self._out_indptr = np.ascontiguousarray(out_csr.indptr, dtype=np.int64)
            self._out_dst = np.ascontiguousarray(out_csr.indices, dtype=np.int64)
            self._out_val = np.ascontiguousarray(out_csr.data, dtype=np.float32)
            self._out_is_inh = np.ascontiguousarray(signs < 0, dtype=np.bool_)

        # Membrane parameters: slow flexor MNs, fast flexor MNs, tonic Ti_ext MNs, INs/ANs
        flex_slow = self.units[0::4].sum(0).bool()
        flex_fast = self.units[1::4].sum(0).bool()
        ext_mn = (self.units[2::4].sum(0) + self.units[3::4].sum(0)).bool()
        self.ext_mn_mask = ext_mn
        self.flex_mn_mask = flex_slow | flex_fast
        self.cap = torch.where(ext_mn, TI_EXT_CAP_PF, torch.where(flex_slow, 14.0, 8.0))
        self.inv_cap = 1.0 / self.cap
        self.threshold = torch.where(
            ext_mn, TI_EXT_VTH_MV,
            torch.where(flex_slow, -48.5, torch.where(flex_fast, -43.5, -45.0)),
        )
        self.refractory = torch.where(flex_slow | flex_fast | ext_mn, 5, 2)
        self.g_tonic = torch.where(ext_mn, TI_EXT_G_TONIC_NS, 0.0)
        self._has_tonic = bool(self.g_tonic.any().item())

        # Anti-phase initial potentials for the 2 Ti_ext MNs per leg
        v_init = np.full(n, -55.0, dtype=np.float32)
        for k in range(6):
            p0 = np.flatnonzero(units[4 * k + 2])
            p1 = np.flatnonzero(units[4 * k + 3])
            v_init[p0] = -60.0
            v_init[p1] = -46.0
        self._v_init = tensor(v_init)

        # Reusable pre-allocated buffers (eliminates per-1ms allocations)
        self._source = torch.zeros(n, dtype=torch.float32, device=device)
        self._exc_buf = torch.zeros(n, dtype=torch.float32, device=device)
        self._inh_buf = torch.zeros(n, dtype=torch.float32, device=device)
        self._g_buf = torch.zeros(n, dtype=torch.float32, device=device)
        self._steady_buf = torch.zeros(n, dtype=torch.float32, device=device)
        self._exp_buf = torch.zeros(n, dtype=torch.float32, device=device)
        self._delayed_t = torch.zeros(18, dtype=torch.float32, device=device)
        self._afferent_t = torch.zeros(len(sn), dtype=torch.float32, device=device)
        self._sn_scratch = np.zeros(len(sn), dtype=np.float32)
        self._mn_scratch = np.zeros(24, dtype=np.float64)
        self.ascending_bool = np.zeros(len(self.an_ids), dtype=bool)
        self._an_id_list = [int(x) for x in self.an_ids]
        self.reset()

    @property
    def ascending(self) -> dict:
        if not self._has_stepped:
            return {}
        return dict(zip(self.an_ids, self.ascending_bool.tolist()))

    @property
    def delay(self):
        # Expose ordered 5x18 delay buffer view for inspection/tests
        idx = (self._delay_ptr + np.arange(NECK_DELAY_MS)) % NECK_DELAY_MS
        return self._delay_buf[idx]

    def reset(self):
        self.legs.reset()
        self.voltage = self._v_init.clone()
        self.spikes = torch.zeros(self.n_nodes, dtype=torch.float32, device=self.device)
        self.ge = torch.zeros(self.n_nodes, dtype=torch.float32, device=self.device)
        self.gi = torch.zeros(self.n_nodes, dtype=torch.float32, device=self.device)
        self.ref = torch.zeros(self.n_nodes, dtype=torch.float32, device=self.device)
        self._delay_buf = np.zeros((NECK_DELAY_MS, 18), dtype=np.float32)
        self._delay_ptr = 0
        self._sens_buf = np.zeros((SENS_DELAY_MS, 4, 6), dtype=np.float64)
        self._sens_ptr = 0
        self.phase = np.arange(len(self.leg), dtype=np.float64) * 0.61803398875 % 1.0
        self.ascending_bool.fill(False)
        self._has_stepped = False
        self.last_sn_spikes = 0
        self.counts = np.zeros((6, 2, 2), dtype=np.float64)

    def _compute_afferents(self, sens_4x6):
        """Convert delayed 4-channel (claw, hook, club, CS) signals to binary SN spikes."""
        vals = sens_4x6[self.sn_sub, self.leg]
        active = vals > self._sn_thresh
        if not np.any(active):
            self._sn_scratch.fill(0.0)
            self.last_sn_spikes = 0
            return False
        frac = np.minimum(vals[active] * self._sn_inv_sat[active], 1.0)
        self.phase[active] += self._sn_max_dt[active] * frac
        fired = self.phase[active] >= 1.0
        self._sn_scratch.fill(0.0)
        if np.any(fired):
            act_idx = np.flatnonzero(active)
            f_idx = act_idx[fired]
            self.phase[f_idx] %= 1.0
            self._sn_scratch[f_idx] = 1.0
            self.last_sn_spikes = int(len(f_idx))
            return True
        self.last_sn_spikes = 0
        return False

    @torch.no_grad()
    def _step_core(self, drive_18: np.ndarray):
        # 1. Exact 5 ms cervical neck delay ring buffer
        slot = self._delay_ptr
        delayed_np = self._delay_buf[slot].copy()
        self._delay_buf[slot] = drive_18
        self._delay_ptr = (slot + 1) % NECK_DELAY_MS

        # 2. Build source spike vector in-place
        self._source.copy_(self.spikes)
        has_delayed_dn = bool(delayed_np[:4].any() or delayed_np[12:].any())
        if has_delayed_dn:
            self._delayed_t.copy_(torch.from_numpy(delayed_np))
            # DNa02_R belongs to both sets: merge in two unique-index passes
            self._source[self._play_idx] = torch.maximum(self._source[self._play_idx], self._delayed_t[:4])
            self._source[self._world_idx] = torch.maximum(self._source[self._world_idx], self._delayed_t[12:])

        # 3. Exact 5 ms delayed flexion-coded FeCO (claw/hook/club) + CS feedback
        s_slot = self._sens_ptr
        if self.feedback:
            if self._compute_afferents(self._sens_buf[s_slot]):
                self._afferent_t.copy_(torch.from_numpy(self._sn_scratch))
                self._source[self.sn] = torch.maximum(self._source[self.sn], self._afferent_t)
        else:
            self.last_sn_spikes = 0

        # 4. Sparse connectome propagation (23,665 neurons, 3,105,275 EM edges)
        if self._is_cpu:
            active_src = np.flatnonzero(self._source.numpy())
            if active_src.size:
                _spmv_active_columns(
                    active_src, self._out_indptr, self._out_dst,
                    self._out_val, self._out_is_inh,
                    self._exc_buf.numpy(), self._inh_buf.numpy(),
                )
            else:
                self._exc_buf.zero_()
                self._inh_buf.zero_()
            exc, inh = self._exc_buf, self._inh_buf
        else:
            exc, inh = torch.mv(self.graph, self._source).chunk(2)

        # 5. Update synaptic conductances + sparse premotor neck pathway
        self.ge.mul_(0.67032005).add_(exc)
        if delayed_np[:12].any():
            for ch in np.flatnonzero(delayed_np[:12]):
                w_ch = self._pw_weights[ch]
                if w_ch.numel():
                    self.ge.index_add_(0, self._pw_targets[ch], w_ch)
        self.gi.mul_(0.8948393).add_(inh)

        # 6. Exact exponential-Euler COBA membrane update (in-place)
        #    g = 1 + ge + g_tonic + gi; steady = (-55 - 70*gi) / g
        self._g_buf.copy_(self.ge).add_(self.gi).add_(1.0)
        if self._has_tonic:
            self._g_buf.add_(self.g_tonic)
        self._steady_buf.copy_(self.gi).mul_(-70.0).add_(-55.0).div_(self._g_buf)
        self._exp_buf.copy_(self._g_buf).mul_(-self.inv_cap).exp_()
        self.voltage.sub_(self._steady_buf).mul_(self._exp_buf).add_(self._steady_buf)
        self.voltage.masked_fill_(self.ref > 0.0, -60.0)
        fired = self.voltage >= self.threshold
        self.spikes.copy_(fired)
        self.voltage.masked_fill_(fired, -60.0)
        self.ref.sub_(1.0).clamp_min_(0.0)
        self.ref = torch.where(fired, self.refractory, self.ref)

        # 7. Compact MN + AN readout (only ~229 elements instead of dense 24x23665 matmul)
        ro = self.spikes[self._readout_idx].cpu().numpy()
        n_mn = self._n_mn_readout
        self._mn_scratch.fill(0.0)
        np.add.at(self._mn_scratch, self._mn_unit, ro[:n_mn])
        self.ascending_bool[:] = ro[n_mn:] > 0.5
        self._has_stepped = True

        mn = self._mn_scratch.reshape(6, 2, 2)
        self.counts += mn
        keys = self.legs.step(mn)

        # 8. Store completed step's mechanosensory state into 5 ms sensory delay ring
        self._sens_buf[s_slot, 0] = self.legs.feco_claw
        self._sens_buf[s_slot, 1] = self.legs.feco_hook
        self._sens_buf[s_slot, 2] = self.legs.feco_club
        self._sens_buf[s_slot, 3] = self.legs.cs_load
        self._sens_ptr = (s_slot + 1) % SENS_DELAY_MS
        return keys

    @torch.no_grad()
    def step(self, dn, *, posture=None, world=None):
        """Advance one biological millisecond.

        ``dn`` contains four binary playing spikes; optional ``posture`` contains
        eight binary hold/extensor spikes; optional ``world`` contains six binary
        descending spikes in WORLD_IDS order.
        """
        drive = np.zeros(18, dtype=np.float32)
        dn_a = np.asarray(dn, dtype=np.float32)
        if dn_a.shape != (4,) or not np.all((dn_a == 0.0) | (dn_a == 1.0)):
            raise ValueError("Expected binary descending spikes")
        drive[:4] = dn_a
        if posture is not None:
            p_a = np.asarray(posture, dtype=np.float32)
            if p_a.shape != (8,) or not np.all((p_a == 0.0) | (p_a == 1.0)):
                raise ValueError("Expected binary descending spikes")
            drive[4:12] = p_a
        if world is not None:
            w_a = np.asarray(world, dtype=np.float32)
            if w_a.shape != (6,) or not np.all((w_a == 0.0) | (w_a == 1.0)):
                raise ValueError("Expected binary descending spikes")
            drive[12:18] = w_a
        return self._step_core(drive)

    @torch.no_grad()
    def step_5ms(self, dn_5x4, *, posture_5x8=None, world_5x6=None):
        """Advance five causal 1 ms motor ticks and return (keys_5x4, an_5x121)."""
        dn_a = np.asarray(dn_5x4, dtype=np.float32)
        if dn_a.shape != (5, 4) or not np.all((dn_a == 0.0) | (dn_a == 1.0)):
            raise ValueError("Expected binary descending spikes with shape (5, 4)")
        drives = np.zeros((5, 18), dtype=np.float32)
        drives[:, :4] = dn_a
        if posture_5x8 is not None:
            p_a = np.asarray(posture_5x8, dtype=np.float32)
            if p_a.shape != (5, 8) or not np.all((p_a == 0.0) | (p_a == 1.0)):
                raise ValueError("Expected binary posture spikes with shape (5, 8)")
            drives[:, 4:12] = p_a
        if world_5x6 is not None:
            w_a = np.asarray(world_5x6, dtype=np.float32)
            if w_a.shape != (5, 6) or not np.all((w_a == 0.0) | (w_a == 1.0)):
                raise ValueError("Expected binary world spikes with shape (5, 6)")
            drives[:, 12:18] = w_a
        keys_5 = np.empty((5, 4), dtype=bool)
        an_5 = np.empty((5, len(self.an_ids)), dtype=bool)
        for i in range(5):
            keys_5[i] = self._step_core(drives[i])
            an_5[i] = self.ascending_bool
        return keys_5, an_5

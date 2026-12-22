"""Opt-in full VFB MANC cord. One synchronous COBA update per ms."""
from collections import deque

import numpy as np
import torch
from scipy.sparse import csr_matrix

from .manc_v12_vnc import (MANC_DN_SPECS, PLAYING_DN_INDICES, _classify_mn,
                           _get_nt_info, _parse_manc_id, load_manc_v12_connectome)
from .pure_bio_complete_fly import build_pure_bio_manc_premotor_and_mn_maps
from .stage3_data import ROOT, census, verify_edges
from .stage3_legs import SixLegs

LEGS = ("T1_L", "T2_L", "T1_R", "T2_R", "T3_L", "T3_R")
# L/R giant fibers, antennal grooming DNs, steering DNa02.
WORLD_IDS = (10002, 10000, 24753, 152849, 10126, 10118)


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
        if node["label"].startswith("MN") and muscle in ("Ti_flex", "Ti_ext"):
            groups[2*k + int(muscle == "Ti_ext")].append(i)
        if "femoral chordotonal" in str(node["classes"]).lower() and node["label"].startswith("SN"):
            senses.append((i, k))
    # Primary/secondary labels separate antagonists here, not speed.
    # Use largest synaptic input within each pool as a fast-unit hypothesis.
    units = np.zeros((24, len(nodes)), np.float32)
    for j, pool in enumerate(groups):
        if len(pool) < 2:
            raise ValueError("Missing antagonist pool")
        pool.sort(key=lambda i: nodes[i]["total_upstream"])
        units[2*j, pool[:-1]] = 1
        units[2*j+1, pool[-1]] = 1
    return by_id, units, np.array(senses).T


def neck(by_id, n):
    """Preserve the modeled Wave 2 premotor drive separately from EM edges."""
    conn = load_manc_v12_connectome()
    mapping = build_pure_bio_manc_premotor_and_mn_maps(conn)
    idx = np.array([by_id[int(b)] for b in conn["node_manc_ids"]])
    out = np.zeros((12, n), np.float32)
    for offset, pool, gain in [(0, "flex", 4.8), (4, "flex", 2.), (4, "inh_ext", .8),
                               (8, "ext", 16.), (8, "inh_flex", 14.)]:
        ip, ix = mapping[pool+"_in_ip"], mapping[pool+"_in_idx"]
        for k in range(4):
            out[offset+k, idx[ix[ip[k]:ip[k+1]]]] = gain
    return out, conn["node_manc_ids"][int(conn["an_start"]):]


class Cord:
    def __init__(self, device="cuda", *, modeled_neck=True, feedback=True):
        nodes, edges = load_graph()
        n = len(nodes)
        by_id, units, (sn, leg) = anatomy(nodes)
        pathway, self.an_ids = neck(by_id, n)
        self.device = device
        tensor = lambda a: torch.as_tensor(a, device=device)
        self.feedback = feedback
        self.pathway = tensor(pathway if modeled_neck else np.zeros_like(pathway))
        self.inputs = tensor([by_id[MANC_DN_SPECS[k][2]] for k in PLAYING_DN_INDICES]
                             + [by_id[b] for b in WORLD_IDS])
        self.an = tensor([by_id[int(b)] for b in self.an_ids])
        self.sn, self.leg = tensor(sn), leg
        self.units = tensor(units)
        self.legs = SixLegs()
        signs = np.array([_get_nt_info(node)[0] for node in nodes])
        dn = np.array([x["label"].startswith("DN") for x in nodes])
        sensory = np.array(["Sensory_neuron" in x["node_labels"] for x in nodes])
        src, dst, weight = edges.T
        # Only nonnegative conductances. Unknown outputs remain structurally
        # present, but silent. Inhibitory glutamate is a CNS approximation.
        gain = np.where(signs < 0, .042, np.where(dn, .010, np.where(sensory, .003, .0014)))
        gain[signs == 0] = 0
        self.silent_edges = int((signs[src] == 0).sum())
        interneuron = np.array([x["label"].startswith("IN") for x in nodes])
        motor = np.array([x["label"].startswith("MN") for x in nodes])
        conductance = gain[src]
        premotor = interneuron[src] & motor[dst]
        conductance[premotor & (signs[src] > 0)] = .060
        conductance[premotor & (signs[src] < 0)] = .030
        matrix = csr_matrix(((conductance*weight).astype(np.float32),
                             (dst + n*(signs[src] < 0), src)), shape=(2*n, n))
        self.graph = torch.sparse_csr_tensor(tensor(matrix.indptr), tensor(matrix.indices),
                                             tensor(matrix.data), size=matrix.shape, device=device)
        slow, fast = self.units[::2].sum(0).bool(), self.units[1::2].sum(0).bool()
        self.cap = torch.where(slow, 14., 8.)
        self.threshold = torch.where(slow, -48.5, torch.where(fast, -43.5, -45.))
        self.refractory = torch.where(slow | fast, 5, 2)
        self.reset()

    def reset(self):
        self.legs.reset()
        self.voltage = torch.full_like(self.cap, -55.)
        self.spikes, self.ge, self.gi, self.ref = [torch.zeros_like(self.cap) for _ in range(4)]
        self.delay = deque(np.zeros((5, 18), np.float32))
        self.phase = np.arange(len(self.leg)) * .61803398875 % 1
        self.ascending = {}
        self.counts = np.zeros((6, 2, 2))

    @torch.no_grad()
    def step(self, dn, *, posture=None, world=None):
        """World contains six binary descending spikes in WORLD_IDS order."""
        drive = np.concatenate((dn, np.zeros(8) if posture is None else posture,
                                np.zeros(6) if world is None else world)).astype(np.float32)
        if drive.shape != (18,) or not np.isin(drive, [0, 1]).all():
            raise ValueError("Expected binary descending spikes")
        self.delay.append(drive)
        delayed = torch.as_tensor(self.delay.popleft(), device=self.device)
        source = self.spikes.clone()
        # DNa02_R belongs to both sets. Merge in two unique-index passes
        # so a quiet odor channel cannot erase a playing spike or vice versa.
        play, world_idx = self.inputs[:4], self.inputs[4:]
        source[play] = torch.maximum(source[play], delayed[:4])
        source[world_idx] = torch.maximum(source[world_idx], delayed[12:])
        if self.feedback:
            # Rate code based only on the previous completed mechanical step.
            self.phase += .04 * self.legs.stretch[self.leg]
            afferent = torch.as_tensor(np.floor(self.phase), device=self.device, dtype=source.dtype)
            self.phase %= 1.
            source[self.sn] = torch.maximum(source[self.sn], afferent)
        exc, inh = (self.graph @ source).chunk(2)
        self.ge.mul_(.67032005).add_(exc).add_(delayed[:12] @ self.pathway)
        self.gi.mul_(.8948393).add_(inh)
        g = 1 + self.ge + self.gi
        steady = (-55 - 70*self.gi) / g
        v = steady + (self.voltage - steady) * torch.exp(-g/self.cap)
        v.masked_fill_(self.ref > 0, -60.)
        fired = v >= self.threshold
        self.spikes = fired.float()
        self.voltage = v.masked_fill(fired, -60.)
        self.ref = torch.where(fired, self.refractory, (self.ref-1).clamp_min(0))
        output = torch.cat((self.units @ self.spikes, self.spikes[self.an])).cpu().numpy()
        self.ascending = dict(zip(self.an_ids, output[24:].astype(bool)))
        mn = output[:24].reshape(6, 2, 2)
        self.counts += mn
        return self.legs.step(mn)

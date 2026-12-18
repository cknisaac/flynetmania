"""Run the original pretrained retina, recurrent optic lobe and saved spatial projection."""
import hashlib
from pathlib import Path
import time

import numpy as np
import torch

from vision.frontend import Vision, SHA256
from vision.projection import normalize, project_activity

PROJECTION = Path("results/projection-001/states.npz")
PROJECTION_SHA = "787bc6a6d88a2509acafe90e734c15367ca038b664404f5a16b329bfeb055340"
MIXES = (818,819,820)
BATCH = 32


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Optics:
    """One continuous visual history per stream. Captured operations have fixed shapes."""

    @torch.no_grad()
    def __init__(self):
        if sha(PROJECTION) != PROJECTION_SHA:
            raise ValueError("Projection archive changed")
        with np.load(PROJECTION) as f:
            self.saved = {k: f[k] for k in f if "response" not in k}
        self.v = v = Vision()
        n = v.net
        p = n._param_api()
        src, dst = n._source_indices.flatten(), n._target_indices.flatten()
        self.w = torch.sparse_coo_tensor(torch.stack([dst,src]), p.edges.weight.flatten(),
                                          (n.n_nodes,n.n_nodes)).coalesce().to_sparse_csr()
        self.v0 = v.state.nodes.activity[0].clone()
        self.state = self.v0.clone()
        self.bias = p.nodes.bias.flatten()
        self.factor = 1 / p.nodes.time_const.flatten().clamp(min=.005)
        self.input = torch.zeros(BATCH, 721)
        self.external = torch.zeros(BATCH, n.n_nodes)
        self.idx = torch.as_tensor(n.stimulus.input_index, dtype=torch.long)
        _, ref = v.read(np.full((41,416,416), .5, dtype=np.float32))
        self.grey = torch.as_tensor(ref[-1])
        self.pool = torch.as_tensor(self.saved["pooling"], dtype=torch.float)
        self.mix = {i:torch.as_tensor(self.saved[f"mix_{i}"], dtype=torch.float) for i in MIXES}
        self.weights = {}
        for i in MIXES:
            for kind in ("combined", "shuffled", "random"):
                key = "contacts" if kind == "combined" else f"{kind}_{i}"
                m = (self.saved["direct"]+self.saved["relay"]) @ normalize(np.sqrt(self.saved[key]))
                self.weights[i,kind] = torch.as_tensor(m, dtype=torch.float)
        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._chunk()
        torch.cuda.current_stream().wait_stream(stream)
        with torch.cuda.graph(self.graph):
            self.result = self._chunk()
        self.state.copy_(self.v0)

    def _chunk(self):
        self.external[:, self.idx] = self.input[:,None,:]
        a = self.state
        out = []
        for stim in self.external.unbind():
            currents = torch.mv(self.w, torch.relu(a))
            a = a + self.factor * (-a + self.bias + currents + stim) * .005
            out.append(a[self.v.index])
        self.state.copy_(a)
        return torch.stack(out)

    @torch.no_grad()
    def eye(self, frames):
        return self.v.eye(torch.as_tensor(frames, dtype=torch.float)[None])[0,:,0]

    @torch.no_grad()
    def stream(self, bank, ids, seed, kinds=("combined",), *, capture_vpn=False):
        """Raster bank and index sequence are a lossless encoding of pixels only."""
        self.state.copy_(self.v0)
        eye = torch.cat([self.eye(bank[i:i+64]) for i in range(0,len(bank),64)])
        n = len(ids)
        inputs = eye[torch.as_tensor(np.pad(ids,(0,(-n)%BATCH)), dtype=torch.long)]
        result = {kind: [] for kind in kinds}
        if capture_vpn:
            result["vpn"] = []
        for start in range(0,len(inputs),1024):
            outputs = []
            for chunk in inputs[start:start+1024].split(BATCH):
                self.input.copy_(chunk)
                self.graph.replay()
                outputs.append(self.result.clone())
            activity = torch.cat(outputs) - self.grey
            projected = ((activity @ self.pool) * self.mix[seed]).sum(1).relu()
            if capture_vpn:
                result["vpn"].append(projected.cpu().numpy())
            for kind in kinds:
                kc = projected @ self.weights[seed,kind]
                x = (kc - .5*kc.mean(1, keepdim=True)).relu().square()
                result[kind].append((x / x.norm(dim=1,keepdim=True).clamp(min=.0001)).cpu().numpy())
        return {k:np.concatenate(arrays)[:n] for k, arrays in result.items()}

    @torch.no_grad()
    def validate(self):
        from vision.stimuli import movie
        x = np.concatenate([movie("spot","down"),movie("flash"),movie("edge","left",-1),
                            movie("blank",frames=20)])
        self.v.reset()
        reference = np.concatenate([self.v.read(b)[1] for b in np.split(x,5)])
        self.state.copy_(self.v0)
        pieces = []
        for b in np.split(x,10):
            self.input.copy_(self.eye(b))
            self.graph.replay()
            pieces.append(self.result.cpu().numpy())
        err = float(abs(reference-np.concatenate(pieces)).max())
        assert err < .0001, err
        expected = project_activity(reference-self.grey.cpu().numpy(), self.saved,818)**2
        expected /= np.maximum(np.linalg.norm(expected, axis=1, keepdims=True),.0001)
        test = self.stream(x,np.arange(len(x)),818)["combined"]
        kc_err = float(abs(test-expected).max())
        assert kc_err < .001, kc_err
        start = time.perf_counter()
        self.stream(x[:4],np.arange(8192)%4,818,("combined","shuffled","random"))
        return dict(max_channel_error=err, max_input_error=kc_err,
                    frames_per_second=8192/(time.perf_counter()-start))


if __name__ == "__main__":
    print(Optics().validate())

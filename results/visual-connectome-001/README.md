# Visual → MB Pass 2 · Connectome-Derived FlyVis Channel Weights

[Results](summary.json) · [Weights](weights.npz) · [Manifest](study.json)

Resolved `240/250` VPNs in FlyWire v783 (`7850` left-side roots across the 10 exported FlyVis types `L1, L2, T4a, T4b, T4c, T4d, T5a, T5b, T5c, T5d`).  
Direct `>= 5`-contact edges reach `1` VPNs; 1+2-hop optic-lobe paths reach **`163`** VPNs (`154` matched native/disk fields).

| Field pooling | Channel weights | Active VPNs | Active KCs | Position | Direction | Speed | Sensory pass (>=70% pos & dir) |
|---|---|---:|---:|---:|---:|---:|---|
| `disk_matched` | `connectome_direct` | 0 | 0 | 50.0% | 50.0% | 50.0% | `False` |
| `disk_matched` | `connectome_2hop_unsigned` | 109 | 100 | 86.5% | 99.5% | 95.0% | `True` |
| `disk_matched` | `connectome_2hop_signed` | 109 | 100 | 86.5% | 99.5% | 95.0% | `True` |
| `disk_matched` | `random_818` | 154 | 129 | 96.5% | 100.0% | 96.5% | `True` |
| `disk_matched` | `random_819` | 154 | 130 | 97.5% | 100.0% | 97.5% | `True` |
| `disk_matched` | `random_820` | 154 | 138 | 97.0% | 98.5% | 96.0% | `True` |
| `native_matched` | `connectome_direct` | 0 | 0 | 50.0% | 50.0% | 50.0% | `False` |
| `native_matched` | `connectome_2hop_unsigned` | 109 | 104 | 88.0% | 100.0% | 94.5% | `True` |
| `native_matched` | `connectome_2hop_signed` | 109 | 104 | 88.0% | 100.0% | 94.5% | `True` |
| `native_matched` | `random_818` | 154 | 138 | 98.0% | 99.5% | 95.5% | `True` |
| `native_matched` | `random_819` | 154 | 134 | 92.5% | 100.0% | 95.5% | `True` |
| `native_matched` | `random_820` | 154 | 138 | 97.5% | 100.0% | 97.5% | `True` |

## Replay

Run `python -m vision.connectome_projection --verify` with `.cache/visual-002` and `runs/visibility-001`.

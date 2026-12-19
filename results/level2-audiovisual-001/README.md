# Level 2 Audio-Visual Whole-Fly Phase Control & Plasticity (`level2-audiovisual-001`)

[Results](summary.json) · [Manifest](study.json) · [Implementation](../../synapses/level2_audiovisual.py) · [Tests](../../tests/test_level2_audiovisual.py)

Closes the statistical-power and plasticity gaps from [sensory-ladder-001](../sensory-ladder-001/README.md) across **6 seeds** (`7201–7203` development + `7301–7303` untouched out-of-sample) using strictly causal `jon_audio` 120 BPM backing percussion (zero chart note leakage, zero supervised beat labels) on the full **`139,248`-neuron FlyWire FAFB v783 whole brain + 3D compliant MuJoCo legs**.

## Part A · Frozen Level 2 Phase-Control Benchmark (`6 Seeds × 3 Noise Draws = 18 Paired Replicates`)

All 4 arms share identical per-replicate `2 Hz` whole-brain noise draws (`shared_noise=True`, `B = 4 <= 6` per GPU batch) and frozen vision-trained `KCg-d -> 11 MBON` weights (`coba_states_6seed.npz`), scored on compliant 3D MuJoCo legs on the unseen 32-bar `song` (`18 × 212 = 3,816` scheduled notes, `3,312` onsets):

| Arm | Pooled `First Great+` (`n=18`) | Dev `7201–7203` FG+ | OOS `7301–7303` FG+ | Med `|dt|` (Pooled / Rep Mean) | `lazer_acc` | `exact_keys` | Misses (Total / Mean) | Mean Utility |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `vision_only` | **8.88%** (`339/3816`) | 9.28% (`177/1908`) | 8.49% (`162/1908`) | 65.0 ms / 64.7 ms | **32.71%** | **9.00%** | 1669 (92.7) | -0.180 |
| `sync_audio` | **8.81%** (`336/3816`) | 8.65% (`165/1908`) | 8.96% (`171/1908`) | 70.0 ms / 67.6 ms | **32.78%** | **8.76%** | 1638 (91.0) | -0.172 |
| `shifted_187ms` | **8.54%** (`326/3816`) | 8.49% (`162/1908`) | 8.60% (`164/1908`) | 65.0 ms / 66.0 ms | **32.64%** | **8.27%** | 1673 (92.9) | -0.183 |
| `antiphase_250ms` | **8.20%** (`313/3816`) | 7.97% (`152/1908`) | 8.44% (`161/1908`) | 65.0 ms / 66.7 ms | **31.92%** | **8.82%** | 1716 (95.3) | -0.199 |

### Part A · Paired Statistics (`sync_audio` vs. Controls, `n = 18` Replicates & `n = 6` Seed Means)

| Contrast | Metric | Replicate Δ (`n=18`) | Rep 95% Boot CI | Rep Wilcoxon `p` | Seed-Mean Δ (`n=6`) | Seed Wilcoxon `p` |
|---|---|---:|---:|---:|---:|---:|
| `sync - vision_only` | `first_great_per_note` | -0.079% | [-1.205%, +1.127%] | `0.8127` | -0.079% | `0.5625` |
| `sync - vision_only` | `median_abs_ms` | +2.917 | [-0.278, +6.528] | `0.1328` | +2.917 | `0.125` |
| `sync - vision_only` | `lazer_acc` | +0.067% | [-1.385%, +1.498%] | `0.8986` | +0.067% | `1` |
| `sync - vision_only` | `exact_keys` | -0.242% | [-1.268%, +0.755%] | `0.7036` | -0.242% | `0.8125` |
| `sync - vision_only` | `misses` | -1.722 | [-6.722, +3.222] | `0.5416` | -1.722 | `0.9375` |
| `sync - vision_only` | `utility` | +0.008 | [-0.026, +0.042] | `0.5509` | +0.008 | `1` |
| `sync - shifted_187ms` | `first_great_per_note` | +0.262% | [-0.629%, +1.205%] | `0.722` | +0.262% | `0.75` |
| `sync - shifted_187ms` | `median_abs_ms` | +1.667 | [-1.250, +4.444] | `0.2773` | +1.667 | `0.1875` |
| `sync - shifted_187ms` | `lazer_acc` | +0.137% | [-1.085%, +1.266%] | `0.5861` | +0.137% | `0.6875` |
| `sync - shifted_187ms` | `exact_keys` | +0.483% | [-0.694%, +1.479%] | `0.2135` | +0.483% | `0.4375` |
| `sync - shifted_187ms` | `misses` | -1.944 | [-5.389, +1.778] | `0.1693` | -1.944 | `0.3438` |
| `sync - shifted_187ms` | `utility` | +0.010 | [-0.016, +0.034] | `0.2121` | +0.010 | `0.4375` |
| `sync - antiphase_250ms` | `first_great_per_note` | +0.603% | [-0.000%, +1.205%] | `0.0822` | +0.603% | `0.1875` |
| `sync - antiphase_250ms` | `median_abs_ms` | +0.972 | [-1.528, +3.750] | `0.6154` | +0.972 | `0.4375` |
| `sync - antiphase_250ms` | `lazer_acc` | +0.857% | [-0.050%, +1.736%] | `0.08938` | +0.857% | `0.03125` |
| `sync - antiphase_250ms` | `exact_keys` | -0.060% | [-1.238%, +1.088%] | `1` | -0.060% | `1` |
| `sync - antiphase_250ms` | `misses` | -4.333 | [-7.889, -1.000] | `0.01846` | -4.333 | `0.03125` |
| `sync - antiphase_250ms` | `utility` | +0.026 | [+0.005, +0.050] | `0.05521` | +0.026 | `0.03125` |

### Part A · Per-Seed Breakdown (Mean Across 3 Paired Noise Draws per Seed)

| Seed (Cohort) | `vision_only` FG+ / Acc / Med | `sync_audio` FG+ / Acc / Med | `shifted_187ms` FG+ / Acc / Med | `antiphase_250ms` FG+ / Acc / Med |
|---|---:|---:|---:|---:|
| `7201` (Dev) | 7.55% / 31.44% / 60.8 ms | 7.86% / 32.48% / 68.3 ms | 6.60% / 29.82% / 70.0 ms | 7.70% / 32.43% / 66.7 ms |
| `7202` (Dev) | 8.81% / 31.59% / 67.5 ms | 9.43% / 33.42% / 70.8 ms | 8.65% / 34.06% / 66.7 ms | 7.70% / 32.64% / 66.7 ms |
| `7203` (Dev) | 11.48% / 33.49% / 60.0 ms | 8.65% / 31.60% / 66.7 ms | 10.22% / 34.88% / 63.3 ms | 8.49% / 30.78% / 62.5 ms |
| `7301` (OOS) | 8.33% / 34.13% / 63.3 ms | 9.12% / 33.82% / 65.0 ms | 8.49% / 32.78% / 65.0 ms | 9.75% / 32.44% / 65.0 ms |
| `7302` (OOS) | 8.81% / 32.72% / 68.3 ms | 9.59% / 32.88% / 66.7 ms | 8.02% / 32.74% / 63.3 ms | 7.70% / 31.97% / 67.5 ms |
| `7303` (OOS) | 8.33% / 32.91% / 68.3 ms | 8.18% / 32.48% / 68.3 ms | 9.28% / 31.58% / 67.5 ms | 7.86% / 31.28% / 71.7 ms |

## Part B · FlyWire FAFB v783 Auditory-to-MB / DN Anatomical Audit

Audited directly on `flywire_v783_csr.npz` (`connections_princeton.csv.gz`, minimum threshold `5` synapses) from all **`359`** `JO-A/B` mechanosensory roots:

| Pathway Stage | Total Neurons | KCs (`KCg-d`) | MBONs (`12 Target`) | DANs | DNs (`4 Target`) | `LAL018_R` |
|---|---:|---:|---:|---:|---:|---|
| Unconstrained 1-hop (`JO-A/B -> X`) | 803 | 0 (0) | 0 (0) | 0 | 80 (0) | False |
| Unconstrained 2-hop | 16,032 | 1 (1) | 0 (0) | 5 | 716 (2) | True |
| Unconstrained 3-hop | 98,516 | 2,479 (31) | 58 (11) | 64 | 1,245 (4) | True |
| Neuropil `AMMC` 1-hop (`6,314` edges) | 740 | 0 (0) | 0 (0) | 0 | 72 (0) | False |
| Neuropil `AMMC -> WED` 2-hop (`15,553` edges, `527` relays) | 2,189 | 0 (0) | 0 (0) | 0 | 150 (1) | False |
| Neuropil `WED` 3rd-hop (`WED_2hop -> X`) | 34,465 | 21 (14) | 29 (7) | 35 | 1,006 (4) | True |

- **Exact `WED_2hop` Direct Contacts:** `14/295` `KCg-d` neurons (`+135/-0` syns); `6` of `11` bilateral MBONs + `MBON20_L` (notably `MBON35_L`: `-289` syns, `MBON32_L`: `-43` syns, `MBON32_R`: `+40` syns, `MBON27_R`: `+5/-15` syns, `MBON11_L`: `-13` syns); all `4` target DNs (`DNp42_L`: `+237/-182`, `DNg13_L`: `+411/-320`, `DNa03_R`: `+524/-425`, `DNa02_R`: `+1484/-1247`).

## Part B · Audio-Visual Plasticity (`practice` with 120 BPM Beat → Unseen `song`, 6 Seeds)

### Level 5 Clean Circuit (`295 KCg-d + 24 AMMC/WED Relays -> 11 MBON` via Local Dop1R1/Dop1R2)

| Condition | 6-Seed `First Great+` | Dev (`7201–7203`) FG+ | OOS (`7301–7303`) FG+ | Med `|dt|` (Pooled / Mean) | `lazer_acc` | `exact_keys` | Misses | Utility |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `vision_trained` | **17.30%** (`220/1272`) | 17.77% | 16.82% | 50.0 ms / 49.6 ms | **43.59%** | **23.64%** | 494 (82.3) | -0.033 |
| `av_trained_sync` | **18.24%** (`232/1272`) | 17.92% | 18.55% | 45.0 ms / 47.5 ms | **44.25%** | **23.73%** | 487 (81.2) | -0.024 |
| `av_trained_shifted_187ms` | **16.90%** (`215/1272`) | 15.41% | 18.40% | 50.0 ms / 50.4 ms | **41.80%** | **22.10%** | 517 (86.2) | -0.067 |
| `av_trained_antiphase_250ms` | **17.69%** (`225/1272`) | 18.08% | 17.30% | 50.0 ms / 48.3 ms | **43.62%** | **23.55%** | 495 (82.5) | -0.035 |
| `av_trained_muted` | **17.92%** (`228/1272`) | 17.30% | 18.55% | 45.0 ms / 47.5 ms | **43.78%** | **22.55%** | 495 (82.5) | -0.033 |

| Level 5 Paired Contrast (`n=6` Seeds) | `First Great+` Δ (95% CI, `p`) | `median |dt|` Δ (`p`) | `lazer_acc` Δ (95% CI, `p`) | `exact_keys` Δ (95% CI, `p`) |
|---|---|---|---|---|
| `av_sync - vision_trained` | +0.94% ([-1.02%, +2.52%], `p=0.5`) | -2.08 ms (`p=0.25`) | +0.66% ([-0.44%, +2.04%], `p=0.5625`) | +0.09% ([-1.99%, +2.17%], `p=1`) |
| `av_sync - av_trained_shifted_187ms` | +1.34% ([+0.08%, +2.83%], `p=0.1875`) | -2.92 ms (`p=0.25`) | +2.45% ([+1.30%, +3.92%], `p=0.03125`) | +1.63% ([-0.54%, +3.26%], `p=0.25`) |
| `av_sync - av_trained_antiphase_250ms` | +0.55% ([-0.39%, +1.42%], `p=0.3125`) | -0.83 ms (`p=1`) | +0.62% ([+0.40%, +0.85%], `p=0.03125`) | +0.18% ([-1.72%, +1.81%], `p=0.8438`) |
| `av_sync - av_trained_muted` | +0.31% ([-0.24%, +1.02%], `p=0.75`) | +0.00 ms (`p=1`) | +0.46% ([-0.79%, +1.63%], `p=0.4375`) | +1.18% ([+0.36%, +2.36%], `p=0.0625`) |

### Level 2 Whole-Brain (`139,248` Neurons + Compliant 3D MuJoCo Legs) Transplant (`n = 6` Seeds)

| Condition | 6-Seed `First Great+` | Dev (`7201–7203`) FG+ | OOS (`7301–7303`) FG+ | Med `|dt|` (Pooled / Mean) | `lazer_acc` | `exact_keys` | Misses | Utility |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `vision_only_frozen` | **8.41%** (`107/1272`) | 9.12% | 7.70% | 70.0 ms / 67.1 ms | **30.61%** | **7.70%** | 589 (98.2) | -0.225 |
| `sync_audio_frozen` | **9.20%** (`117/1272`) | 9.59% | 8.81% | 65.0 ms / 64.6 ms | **32.76%** | **8.15%** | 567 (94.5) | -0.187 |
| `av_trained_sync` | **8.33%** (`106/1272`) | 9.59% | 7.08% | 70.0 ms / 69.2 ms | **30.30%** | **6.97%** | 586 (97.7) | -0.224 |
| `av_trained_shifted_187ms` | **9.20%** (`117/1272`) | 8.33% | 10.06% | 65.0 ms / 65.8 ms | **32.40%** | **7.43%** | 571 (95.2) | -0.194 |
| `av_trained_antiphase_250ms` | **9.36%** (`119/1272`) | 9.43% | 9.28% | 65.0 ms / 65.8 ms | **32.99%** | **9.87%** | 545 (90.8) | -0.169 |
| `av_trained_muted` | **8.02%** (`102/1272`) | 9.28% | 6.76% | 65.0 ms / 62.5 ms | **31.87%** | **8.79%** | 587 (97.8) | -0.210 |

| Level 2 Paired Contrast (`n=6` Seeds, Matched Draw 0) | `First Great+` Δ (95% CI, `p`) | `median |dt|` Δ (`p`) | `lazer_acc` Δ (95% CI, `p`) | `exact_keys` Δ (95% CI, `p`) |
|---|---|---|---|---|
| `av_sync - vision_only_frozen` | -0.08% ([-2.04%, +1.89%], `p=1`) | +2.08 ms (`p=0.25`) | -0.30% ([-1.83%, +1.23%], `p=0.8438`) | -0.72% ([-2.36%, +0.72%], `p=0.625`) |
| `av_sync - sync_audio_frozen` | -0.86% ([-2.99%, +0.71%], `p=0.6875`) | +4.58 ms (`p=0.125`) | -2.46% ([-4.68%, -0.21%], `p=0.1562`) | -1.18% ([-3.89%, +1.99%], `p=0.6875`) |
| `av_sync - av_trained_shifted_187ms` | -0.86% ([-3.07%, +1.34%], `p=1`) | +3.33 ms (`p=0.25`) | -2.10% ([-4.22%, -0.10%], `p=0.2188`) | -0.45% ([-2.45%, +2.36%], `p=0.5625`) |
| `av_sync - av_trained_antiphase_250ms` | -1.02% ([-3.46%, +1.42%], `p=0.4688`) | +3.33 ms (`p=0.25`) | -2.69% ([-4.79%, -0.52%], `p=0.09375`) | -2.90% ([-4.53%, -1.00%], `p=0.0625`) |
| `av_sync - av_trained_muted` | +0.31% ([-1.18%, +2.04%], `p=1`) | +6.67 ms (`p=0.0625`) | -1.56% ([-2.49%, -0.60%], `p=0.0625`) | -1.81% ([-3.44%, -0.27%], `p=0.125`) |

## Replay & Verification

```powershell
$env:VISUAL_KC_CACHE=".cache/visual-002"
.\.venv\Scripts\python.exe -m synapses.level2_audiovisual --verify
.\.venv\Scripts\python.exe -m pytest tests/test_level2_audiovisual.py -q
```

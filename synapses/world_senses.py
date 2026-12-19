"""Synthetic peripheral spike inputs for the whole-brain simulator."""
from __future__ import annotations

import numpy as np

# FlyWire FAFB v783 root IDs and annotations from the local neurons.tsv.
GROUPS = {'odor_A': [(720575940603659488, 'ORN_VA7m'),
            (720575940605661361, 'ORN_VA7m'),
            (720575940613785041, 'ORN_VA7m'),
            (720575940615750075, 'ORN_VA7m'),
            (720575940619674795, 'ORN_VA7m'),
            (720575940621396044, 'ORN_VA7m'),
            (720575940621844137, 'ORN_VA7m'),
            (720575940622360358, 'ORN_VA7m'),
            (720575940623729907, 'ORN_VA7m'),
            (720575940626601093, 'ORN_VA7m'),
            (720575940628372327, 'ORN_VA7m'),
            (720575940628958842, 'ORN_VA7m')],
 'odor_B': [(720575940605343921, 'ORN_V'),
            (720575940606053041, 'ORN_V'),
            (720575940607239947, 'ORN_V'),
            (720575940607637340, 'ORN_V'),
            (720575940612700450, 'ORN_V'),
            (720575940612704802, 'ORN_V'),
            (720575940612901807, 'ORN_V'),
            (720575940613699807, 'ORN_V'),
            (720575940614037533, 'ORN_V'),
            (720575940614053149, 'ORN_V'),
            (720575940614053405, 'ORN_V'),
            (720575940614054685, 'ORN_V')],
 'odor_C': [(720575940608376132, 'ORN_DP1m'),
            (720575940609924306, 'ORN_DP1m'),
            (720575940610185221, 'ORN_DP1m'),
            (720575940613118610, 'ORN_DP1m'),
            (720575940613664874, 'ORN_DP1m'),
            (720575940615696490, 'ORN_DP1m'),
            (720575940617433142, 'ORN_DP1m'),
            (720575940617534676, 'ORN_DP1m'),
            (720575940618293883, 'ORN_DP1m'),
            (720575940619219627, 'ORN_DP1m'),
            (720575940621482665, 'ORN_DP1m'),
            (720575940622242253, 'ORN_DP1m')],
 'odor_D': [(720575940611762329, 'ORN_DL2d'),
            (720575940612096370, 'ORN_DL2d'),
            (720575940615398075, 'ORN_DL2d'),
            (720575940615629173, 'ORN_DL2d'),
            (720575940623090412, 'ORN_DL2d'),
            (720575940623607527, 'ORN_DL2d'),
            (720575940625709720, 'ORN_DL2d'),
            (720575940626769304, 'ORN_DL2d'),
            (720575940628202089, 'ORN_DL2d'),
            (720575940628690423, 'ORN_DL2d'),
            (720575940628961644, 'ORN_DL2d'),
            (720575940629343799, 'ORN_DL2d')],
 'sweet': [(720575940606002609, 'LB3c'),
           (720575940608305161, 'LB3c'),
           (720575940612010137, 'LB3c'),
           (720575940612445938, 'LB3c'),
           (720575940612579053, 'LB3c'),
           (720575940612612581, 'LB3c'),
           (720575940612670570, 'LB3c'),
           (720575940612950568, 'LB3c'),
           (720575940613601698, 'LB3c'),
           (720575940616742657, 'LB3c'),
           (720575940616885538, 'LB3c'),
           (720575940617000768, 'LB3c')],
 'bitter': [(720575940602353632, 'LB1d'),
            (720575940603266592, 'LB1c'),
            (720575940604027168, 'LB1a'),
            (720575940604714528, 'LB1c'),
            (720575940610259370, 'LB1a'),
            (720575940610481370, 'LB1d'),
            (720575940610483162, 'LB1b'),
            (720575940610773090, 'LB1c'),
            (720575940613061118, 'LB1c'),
            (720575940614281266, 'LB1d'),
            (720575940615641798, 'LB1d'),
            (720575940617094208, 'LB1a')],
 'wind_C': [(720575940602720940, 'JO-CA1'),
            (720575940604753437, 'JO-CL'),
            (720575940605219500, 'JO-CA1'),
            (720575940605800369, 'JO-CA1'),
            (720575940607651083, 'JO-CM'),
            (720575940607765259, 'JO-CL'),
            (720575940608784579, 'JO-CA1'),
            (720575940609003733, 'JO-CM'),
            (720575940609065173, 'JO-CM'),
            (720575940610079857, 'JO-CA2'),
            (720575940610621742, 'JO-CA2'),
            (720575940612217818, 'JO-CL')],
 'wind_E': [(720575940600646173, 'JO-EV6'),
            (720575940602132509, 'JO-EV2'),
            (720575940602506208, 'JO-EV2'),
            (720575940604122982, 'JO-ED2_a'),
            (720575940604879025, 'JO-ED1'),
            (720575940604976318, 'JO-ED1'),
            (720575940605860710, 'JO-ED2_b'),
            (720575940605919334, 'JO-ED2_b'),
            (720575940605929161, 'JO-ED2_a'),
            (720575940605997233, 'JO-EV3'),
            (720575940606154370, 'JO-ED2_a'),
            (720575940606912386, 'JO-ED1')],
 'bristle_head': [(720575940603728561, 'BM_Ant'),
                  (720575940604340448, 'BM_vOcci_vPoOr'),
                  (720575940604425644, 'BM_Hau'),
                  (720575940605185312, 'BM_Taste'),
                  (720575940605426110, 'BM_MaPa'),
                  (720575940605697824, 'BM_Fr'),
                  (720575940606101634, 'BM_dPoOr'),
                  (720575940606986691, 'BM_Fr'),
                  (720575940607635012, 'BM_Fr'),
                  (720575940607770972, 'BM_dPoOr'),
                  (720575940607931145, 'BM_vOcci_vPoOr'),
                  (720575940608606421, 'BM_vOcci_vPoOr')],
 'bristle_eye': [(720575940603029472, 'BM_InOm'),
                 (720575940603183840, 'BM_InOm'),
                 (720575940603198432, 'BM_InOm'),
                 (720575940603639724, 'BM_InOm'),
                 (720575940604210976, 'BM_InOm'),
                 (720575940604211744, 'BM_InOm'),
                 (720575940604217534, 'BM_InOm'),
                 (720575940604236768, 'BM_InOm'),
                 (720575940604249824, 'BM_InOm'),
                 (720575940604257638, 'BM_InOm'),
                 (720575940604272672, 'BM_InOm'),
                 (720575940604273632, 'BM_InOm')],
 'grooming': [(720575940604299454, 'JO-FD1'),
              (720575940604810668, 'JO-FV'),
              (720575940604901310, 'JO-FV'),
              (720575940604973746, 'JO-unclear'),
              (720575940605691424, 'JO-FV'),
              (720575940606222428, 'JO-FV'),
              (720575940606239243, 'JO-FV'),
              (720575940606415317, 'JO-FV'),
              (720575940606431189, 'JO-FV'),
              (720575940606611401, 'JO-FV'),
              (720575940606657493, 'JO-FV'),
              (720575940606800341, 'JO-FV')]}

def _envelope(rng, duration, mean_gap, rise, decay):
    """Shared causal pulses with exponentially decaying tails."""
    t = np.arange(duration, dtype=np.float32)
    env = np.zeros(duration, dtype=np.float32)
    onset = int(rng.integers(0, max(1, int(mean_gap))))
    while onset < duration:
        age = t[onset:] - onset
        pulse = (1 - np.exp(-age / rise)) * np.exp(-age / decay)
        np.maximum(env[onset:], pulse, out=env[onset:])
        onset += max(1, int(rng.exponential(mean_gap)))
    return env


def build(root_ids, duration_ms, seed):
    """Return brain indices, 1 ms binary peripheral spikes and JSON audit."""
    roots = np.asarray(root_ids)
    if roots.ndim != 1 or duration_ms < 0:
        raise ValueError("Expected a root vector and nonnegative duration")
    lookup = {int(root): i for i, root in enumerate(roots)}
    if len(lookup) != len(roots):
        raise ValueError("Duplicate root IDs")
    missing = [r for group in GROUPS.values() for r, _ in group if r not in lookup]
    if missing:
        raise ValueError(f"Missing FlyWire roots: {missing[:4]}")
    rng = np.random.default_rng(seed)
    indices = []
    blocks = []
    groups = {}
    # Rates in Hz and times in ms are illustrative synthetic stimulus parameters.
    for name, cells in GROUPS.items():
        if name.startswith("odor"):
            gap, rise, decay, baseline, peak = 1600, 35, 400, 2, 65
        elif name in ("sweet", "bitter"):
            gap, rise, decay, baseline, peak = 6000, 10, 220, 0.5, 85
        elif name.startswith("wind"):
            gap, rise, decay, baseline, peak = 1000, 60, 500, 2, 45
        else:
            gap, rise, decay, baseline, peak = 2500, 3, 70, 0.5, 100
        env = _envelope(rng, duration_ms, gap, rise, decay)
        gain = rng.uniform(0.75, 1.25, len(cells)).astype(np.float32)
        rate = baseline + peak * env[:, None] * gain[None, :]
        spikes = (rng.random(rate.shape) < rate / 1000).astype(np.uint8)
        start = len(indices)
        indices.extend(lookup[r] for r, _ in cells)
        blocks.append(spikes)
        groups[name] = {
            "columns": list(range(start, len(indices))),
            "root_ids": [str(r) for r, _ in cells],
            "annotations": [label for _, label in cells],
        }
    drive = np.concatenate(blocks, axis=1)
    audit = {
        "seed": int(seed), "duration_ms": int(duration_ms),
        "source": "FlyWire FAFB v783 neurons.tsv",
        "stimulus": "synthetic independent sensory pulses",
        "groups": groups,
        "native_path_examples": PATH_EXAMPLES,
        "motor_path_examples": MOTOR_PATHS,
        "limitations": ["Illustrative rates, no receptor kinetics or body feedback",
                        "Native downstream connections must be simulated separately"],
    }
    return np.asarray(indices, dtype=np.int64), drive, audit


# Native v783 signed CSR examples, aggregated across neuropils.
PATH_EXAMPLES = {'direct': {'odor_A': [{'roots': ['720575940603659488', '720575940609282825'],
                        'types': ['ORN_VA7m', 'lLN2F_b'],
                        'signed_synapses': [6]},
                       {'roots': ['720575940603659488', '720575940609891886'],
                        'types': ['ORN_VA7m', 'VA7m_lPN'],
                        'signed_synapses': [10]}],
            'odor_B': [{'roots': ['720575940605343921', '720575940609282825'],
                        'types': ['ORN_V', 'lLN2F_b'],
                        'signed_synapses': [6]},
                       {'roots': ['720575940605343921', '720575940612714723'],
                        'types': ['ORN_V', 'M_l2PNl22'],
                        'signed_synapses': [40]}],
            'odor_C': [{'roots': ['720575940608376132', '720575940605758142'],
                        'types': ['ORN_DP1m', 'lLN2F_a'],
                        'signed_synapses': [23]},
                       {'roots': ['720575940608376132', '720575940606762686'],
                        'types': ['ORN_DP1m', 'M_l2PNl20'],
                        'signed_synapses': [118]}],
            'odor_D': [{'roots': ['720575940611762329', '720575940605421442'],
                        'types': ['ORN_DL2d', 'DL2d_adPN'],
                        'signed_synapses': [14]},
                       {'roots': ['720575940611762329', '720575940609282825'],
                        'types': ['ORN_DL2d', 'lLN2F_b'],
                        'signed_synapses': [8]}],
            'sweet': [{'roots': ['720575940606002609', '720575940605162924'],
                       'types': ['LB3c', 'DNpe030'],
                       'signed_synapses': [5]},
                      {'roots': ['720575940606002609', '720575940612648106'],
                       'types': ['LB3c', 'DNg67'],
                       'signed_synapses': [7]}],
            'bitter': [{'roots': ['720575940602353632', '720575940609030776'],
                        'types': ['LB1d', 'CB2388'],
                        'signed_synapses': [7]},
                       {'roots': ['720575940602353632', '720575940610956334'],
                        'types': ['LB1d', 'CL114'],
                        'signed_synapses': [8]}],
            'wind_C': [{'roots': ['720575940602720940', '720575940605214636'],
                        'types': ['JO-CA1', 'CB3876'],
                        'signed_synapses': [8]},
                       {'roots': ['720575940602720940', '720575940609673369'],
                        'types': ['JO-CA1', ''],
                        'signed_synapses': [18]}],
            'wind_E': [{'roots': ['720575940600646173', '720575940603930046'],
                        'types': ['JO-EV6', 'CB1125'],
                        'signed_synapses': [9]},
                       {'roots': ['720575940600646173', '720575940605667458'],
                        'types': ['JO-EV6', 'CB2440'],
                        'signed_synapses': [7]}],
            'bristle_head': [{'roots': ['720575940603728561', '720575940608716809'],
                              'types': ['BM_Ant', 'DNge133'],
                              'signed_synapses': [16]},
                             {'roots': ['720575940603728561', '720575940609957315'],
                              'types': ['BM_Ant', 'CB0496'],
                              'signed_synapses': [18]}],
            'bristle_eye': [{'roots': ['720575940603029472', '720575940605119776'],
                             'types': ['BM_InOm', 'AN_GNG_SAD_2'],
                             'signed_synapses': [5]},
                            {'roots': ['720575940603029472', '720575940616553300'],
                             'types': ['BM_InOm', 'AN_AVLP_GNG_4'],
                             'signed_synapses': [5]}],
            'grooming': [{'roots': ['720575940604299454', '720575940609957315'],
                          'types': ['JO-FD1', 'CB0496'],
                          'signed_synapses': [8]},
                         {'roots': ['720575940604299454', '720575940613632997'],
                          'types': ['JO-FD1', 'AN_multi_60'],
                          'signed_synapses': [5]}]},
 'orn_pn_kc_apl': [{'roots': ['720575940605343921',
                              '720575940626143806',
                              '720575940633785369',
                              '720575940613583001'],
                    'types': ['ORN_V', 'V_ilPN', 'KCg-d', 'APL'],
                    'signed_synapses': [37, 9, 20]},
                   {'roots': ['720575940605343921',
                              '720575940630546540',
                              '720575940633785369',
                              '720575940613583001'],
                    'types': ['ORN_V', 'V_ilPN', 'KCg-d', 'APL'],
                    'signed_synapses': [37, 15, 20]},
                   {'roots': ['720575940606053041',
                              '720575940626143806',
                              '720575940633785369',
                              '720575940613583001'],
                    'types': ['ORN_V', 'V_ilPN', 'KCg-d', 'APL'],
                    'signed_synapses': [27, 9, 20]}]}

# Positive-edge paths of at most four hops.
MOTOR_PATHS = {'GF': {'group': 'bristle_head',
        'roots': ['720575940603728561',
                  '720575940618426021',
                  '720575940617123814',
                  '720575940622838154'],
        'positive_synapses': [6, 73, 110]},
 'aDN': {'group': 'bristle_head',
         'roots': ['720575940603728561',
                   '720575940615043222',
                   '720575940620124143',
                   '720575940626140164',
                   '720575940620158843'],
         'positive_synapses': [8, 8, 19, 6]},
 'MDN': {'group': 'bristle_head',
         'roots': ['720575940603728561', '720575940615043222', '720575940616026939'],
         'positive_synapses': [8, 10]}}

# Stage 3 training · 2026-12-22

Keep [qualified mechanics](STAGE3_QUALIFICATION.md) and [Wave 2 learning](WAVE2.md) fixed. [Handler et al.](https://www.sciencedirect.com/science/article/pii/S0092867419306117) support timing-dependent dopamine pathways. The transfer to audio and motor eligibility remains a hypothesis. Reuse the [native study](../synapses/wave2_study.py), [delayed OD9 feedback](../synapses/wave2_feedback.py), existing FlyWire and audited VFB caches and three training streams. No new biological parameters or held-out charts.

Reopen baseline 004 before a synthetic learning smoke test. Discard its weights. Record naive CC, train once on AiAe, CC and FD in the original order with seeds 8101–8103, then compare frozen and naive using 8100 on each map. Save checkpoints and physical events, reopen every replay before continuing, report excess presses and rotated accuracy separately. Tests on training maps measure within-pool change only. Keep all weights local.

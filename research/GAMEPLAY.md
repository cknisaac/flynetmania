# Gameplay validation scope

Use [pinned lazer 2026.1117.0 references](PIPELINE.md#timing-reference) for native OD9, normal speed, no mods. Rechecked [difficulty ranges](https://github.com/ppy/osu/blob/2026.1117.0-lazer/osu.Game.Rulesets.Mania/Scoring/ManiaHitWindows.cs#L10-L16), [inclusive lookup and expiry](https://github.com/ppy/osu/blob/2026.1117.0-lazer/osu.Game/Rulesets/Scoring/HitWindows.cs#L77-L96) and [ordinary note handling](https://github.com/ppy/osu/blob/2026.1117.0-lazer/osu.Game.Rulesets.Mania/Objects/Drawables/DrawableNote.cs). Use independent decimal arithmetic for every 0.01 ms offset within ±200 ms. Exercise the live scheduler and independent replay every 5 ms including expiry and minimum supported separation. Check raster crossings, lane permutation, simultaneous input, release, latency and scalar rewards with synthetic fixtures. Reject silent truncation of invalid chart times. Keep existing recordings closed. Scripted test inputs never train or evaluate a fly.

## Alternatives for measuring learning

| Candidate | Implementation and validation burden | Scientific tradeoff |
|---|---|---|
| Original single-lane constant-speed task with OD9 | Lowest. Existing renderer, single switch, exact offset oracle. Vary gaps and speeds on fresh generated charts. | Preserves visual timing. Cannot show lane choice or chord coordination. |
| Original fixed-period one-button pulse task | Simple phase error against a metronome. Test surprise omissions, jitter and blank trials. | Can be solved by memorizing a period. Use only as a control. |
| StepMania tap-only four-panel subset | [Player source](https://github.com/stepmania/stepmania/blob/5_1-new/src/Player.cpp) exposes timing preferences including scale and addition. Freeze settings, timing segments and note types before comparing scores. | Similar lane demands and another timing engine to verify. No clear advantage over existing taps. |
| Quaver 4K | [Official API](https://github.com/Quaver/Quaver.API) includes map and replay parsing. Useful for independent input fixtures. Parsing alone does not establish identical judgments. | Comparable visual and chord demands. Would require a separate reference scorer and settings. |

Use generated fixtures to avoid asset dependencies. Keep OD9 as the common yardstick. No alternative client was benchmarked. Full client equivalence would require native replay comparisons, overlapping same-lane notes, holds, chart import, scrolling changes, audio synchronization, score and combo. Our stimulus continues to scroll after judgment, uses a fixed virtual actuator and intentionally provides per-key utility instead of client scoring.

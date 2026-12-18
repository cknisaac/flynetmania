# Native OD9 comparison

Use [official Windows release](https://github.com/ppy/osu/releases/tag/2026.1117.0-lazer), full package SHA256 e0f0cc9ccf13a72f7220dc0b7252997e9a46b5d9c3509d5903d23b8bc98fa824, [source](https://github.com/ppy/osu/tree/078f5a226368e62fd2974f8eb167303b41d71cab) and [previous scope](GAMEPLAY.md). No vendored game assets. Use generated inputs only.

1. Compare real player DOWNs and missed notes against the native [ordinary note](https://github.com/ppy/osu/blob/2026.1117.0-lazer/osu.Game.Rulesets.Mania/Objects/Drawables/DrawableNote.cs) including the late expiry tick.
2. Exercise [column ordering](https://github.com/ppy/osu/blob/2026.1117.0-lazer/osu.Game.Rulesets.Mania/UI/OrderedHitPolicy.cs) for overlapping windows and independent lanes.
3. Exercise holds against [upstream input tests](https://github.com/ppy/osu/blob/2026.1117.0-lazer/osu.Game.Rulesets.Mania.Tests/TestSceneHoldNoteInput.cs), including dropped and reacquired holds, missed heads and release lenience.
4. Use native decoding and [mania scoring](https://github.com/ppy/osu/blob/2026.1117.0-lazer/osu.Game.Rulesets.Mania/Scoring/ManiaScoreProcessor.cs) where possible. Record score, accuracy, combo and event results independently of learning utility. Keep note times private to the environment.

Target native OD9 1x without mods, original stimuli and virtual switches. Separate evidence about compiled ruleset behavior from desktop rendering, OS polling and device latency. Preserve old benchmarks. No learning from fixtures.

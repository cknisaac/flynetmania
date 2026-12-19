# Undertow

Open [index.html](index.html) directly in recent Chrome or Edge. No server, installation or upload is needed. Play Low Tide on either difficulty or drop a local .osz file onto the page and select a native four-key chart.

- Press D F J K from left to right or touch the four pads. Match the white line. Release a long bar when its tail arrives.
- Space plays or pauses, Escape pauses, R restarts. Audio output delay is compensated automatically. Start at 0 ms fine offset. If taps consistently register late, increase it. If early, decrease it. The browser remembers this adjustment when local storage is available.
- Judgments show 300+, 300, 200, 100, 50 or 0. The 300+ tier earns 320 points and 0 means a miss. Negative milliseconds mean early and positive mean late. The score scales to one million. OD9 windows are fixed across maps. Breaking a hold resets combo. Regrab to recover at most 50 on release.

The [engine](engine.js) handles native 4K taps and holds, including simultaneous and repeated notes. It reads stored or deflated archives up to 256 MiB with UTF-8 paths and browser-decodable music up to 96 MiB compressed as an audio file. Decoding long songs uses memory. Absolute chart times drive play at constant visual speed. No scrolling effects, conversion from other modes, storyboard, custom hitsounds, skins or online scoring. Validation covers generated fixtures. Legacy archives and device latency may vary.

Run `node --test game/test.cjs` from the repository root. See [design and references](PLAN.md).

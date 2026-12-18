using osu.Framework.Timing;
using osu.Game.Beatmaps;
using osu.Game.Beatmaps.ControlPoints;
using osu.Game.Rulesets.Mania.Objects;
using osu.Game.Rulesets.Mania.Objects.Drawables;
using osu.Game.Rulesets.Mania.Scoring;
using osu.Game.Rulesets.Scoring;
using System.Text.Json;

foreach (var test in JsonSerializer.Deserialize<int[][]>(File.ReadAllText(args[0])))
{
    var n = new Note { StartTime = test[0] };
    n.ApplyDefaults(new ControlPointInfo(), new BeatmapDifficulty { OverallDifficulty = 9 });
    var clock = new ManualClock();
    using var d = new Probe { Clock = new FramedClock(clock) };
    d.Apply(n);
    for (int t = 5; t <= test[0] + 125; t += 5)
    {
        clock.CurrentTime = t;
        d.Clock.ProcessFrame();
        d.Tick(false);
        if (test.Skip(1).Contains(t)) d.Tick(true);
        if (!d.Judged) continue;
        Console.WriteLine($"{t} {d.Result.Type}");
        break;
    }
}

class Probe : DrawableNote
{
    public void Tick(bool pressed) => UpdateResult(pressed);
}

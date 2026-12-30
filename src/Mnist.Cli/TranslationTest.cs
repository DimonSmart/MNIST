using Mnist.Core;

namespace Mnist.Cli;

internal static class TranslationTest
{
    private sealed record ShiftResult(int Dx, int Dy, Metrics Metrics);
    private sealed record ShiftMean(int Distance, double Accuracy, double MacroF1);
    private sealed record ShiftProfile(ExperimentConfig Config, int CheckpointGeneration, int ChampionGeneration,
        string TestFingerprint, IReadOnlyList<ShiftResult> Shifts, IReadOnlyList<ShiftMean> MeanByDistance);

    private static Sample Shift(Sample sample, int dx, int dy)
    {
        float[] shifted = new float[784];
        var pixels = sample.Pixels.Span;
        for (int y = 0; y < 28; y++)
            for (int x = 0; x < 28; x++)
            {
                int sx = x - dx, sy = y - dy;
                if ((uint)sx < 28 && (uint)sy < 28)
                    shifted[y * 28 + x] = pixels[sy * 28 + sx];
            }
        return new Sample(shifted, sample.Label);
    }

    public static async Task<int> Run(Options options, CancellationToken token)
    {
        string directory = Path.GetFullPath(options.String("output", "runs/experiment"));
        Checkpoint checkpoint = CheckpointStore.Load(Path.Combine(directory, "checkpoint.json"));
        if (checkpoint.Config.Resolution != 28 || checkpoint.Config.Features != InputFeatureMode.Raw)
            throw new ArgumentException("Translation test requires a raw28 model.");
        Champion champion = checkpoint.Champion ?? throw new InvalidDataException("No champion in checkpoint.");
        string testDir = options.String("test-dir", "data/test");
        if (options.Flag("download-test")) await OfficialTest.Download(testDir, token);
        if (!OfficialTest.IsVerified(testDir))
            throw new InvalidDataException("Official MNIST test not present/verified; use --download-test.");
        var data = MnistDataset.Load(testDir, "t10k");
        if (data.Count != 10000 || data.Rows != 28 || data.Columns != 28)
            throw new InvalidDataException("Unexpected official MNIST test dimensions.");
        var samples = data.All(28, InputFeatureMode.Raw);
        var graph = new GraphEvaluator(champion.Genome);
        var results = new List<ShiftResult>();
        void Evaluate(int dx, int dy)
        {
            token.ThrowIfCancellationRequested();
            Sample[] shifted = dx == 0 && dy == 0 ? samples : samples.Select(s => Shift(s, dx, dy)).ToArray();
            Metrics metrics = Scoring.Measure(graph, shifted, token);
            results.Add(new ShiftResult(dx, dy, metrics));
            Console.WriteLine(FormattableString.Invariant($"shift ({dx},{dy}) samples={metrics.Samples}: {Results.MetricsLine(metrics)}"));
        }
        Evaluate(0, 0);
        for (int distance = 1; distance <= 3; distance++)
        {
            Evaluate(0, -distance); Evaluate(0, distance);
            Evaluate(-distance, 0); Evaluate(distance, 0);
        }
        var averages = Enumerable.Range(1, 3).Select(distance =>
        {
            var group = results.Where(r => Math.Abs(r.Dx) + Math.Abs(r.Dy) == distance).ToArray();
            return new ShiftMean(distance, group.Average(r => r.Metrics.Accuracy), group.Average(r => r.Metrics.MacroF1));
        }).ToArray();
        CheckpointStore.WriteJson(Path.Combine(directory, "shift-test.json"), new ShiftProfile(
            checkpoint.Config, checkpoint.NextGeneration, champion.Generation, data.Fingerprint, results, averages));
        return 0;
    }
}

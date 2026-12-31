using System.Diagnostics;
using System.Globalization;
using System.Numerics;
using Mnist.Core;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
if (args.Length is not (2 or 3))
    throw new ArgumentException("Usage: <checkpoint.json> <MNIST training data directory> [workers]");
var checkpoint = CheckpointStore.Load(args[0]);
int workers = args.Length == 3 ? int.Parse(args[2], CultureInfo.InvariantCulture) : 2;
var cfg = checkpoint.Config;
if (cfg.Resolution != 28 || cfg.Features != InputFeatureMode.Raw)
    throw new ArgumentException("This benchmark requires raw 28×28 input.");
var dataset = MnistDataset.Load(args[1], "train");
var split = dataset.Split(cfg.TrainCount, cfg.ValidationCount, cfg.Resolution, cfg.Seed, cfg.Features);
if (split.Fingerprint != checkpoint.TrainFingerprint) throw new InvalidDataException("Fingerprint mismatch");
var samples = Evolution.Batch(split.Train, cfg.BatchSize, cfg.Seed, checkpoint.NextGeneration + 1);
Fitness[] Evaluate(bool packed) => Evolution.EvaluatePopulation(checkpoint.Population, samples, workers, packedBatch: packed);
void Same(Fitness[] a, Fitness[] b)
{
    if (!a.SequenceEqual(b) ||
        !Evolution.Rank(a, cfg.LinkPenalty, cfg.AccuracyWeight).SequenceEqual(Evolution.Rank(b, cfg.LinkPenalty, cfg.AccuracyWeight)))
        throw new InvalidOperationException("SIMD fitness/rank differs from scalar.");
}

Same(Evaluate(false), Evaluate(true)); // warm both
Console.WriteLine($"seed={cfg.Seed} gen={checkpoint.NextGeneration} population={cfg.Population} batch={samples.Length} workers={workers} lanes={Vector<float>.Count} hardware={Vector.IsHardwareAccelerated}");
Console.WriteLine("seed,generation,repeat,scalar_seconds,packed_seconds,speedup,scores_and_rank_equal");
var ratios = new List<double>();
for (int i = 0; i < 5; i++)
{
    (Fitness[] Scores, double Seconds) Measure(bool packed)
    {
        var timer = Stopwatch.StartNew();
        var scores = Evaluate(packed);
        return (scores, timer.Elapsed.TotalSeconds);
    }
    (Fitness[] Scores, double Seconds) scalar, packed;
    if (i % 2 == 0) { scalar = Measure(false); packed = Measure(true); }
    else { packed = Measure(true); scalar = Measure(false); }
    Same(scalar.Scores, packed.Scores);
    ratios.Add(scalar.Seconds / packed.Seconds);
    Console.WriteLine($"{cfg.Seed},{checkpoint.NextGeneration},{i + 1},{scalar.Seconds:R},{packed.Seconds:R},{ratios[^1]:R},true");
}
Console.WriteLine($"Median speedup: {ratios.Order().ElementAt(2):F3}x");

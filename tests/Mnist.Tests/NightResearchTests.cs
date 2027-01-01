using System.Collections.Immutable;
using System.Text.Json;
using Mnist.Core;
using Xunit;

namespace Mnist.Tests;

public sealed class NightResearchTests
{
    private static DataSplit Data()
    {
        Sample[] Make(int count, float offset) => Enumerable.Range(0, count).Select(i =>
        {
            var pixels = new float[16];
            pixels[i % 10] = 0.75f;
            pixels[15] = offset + i / 1000f;
            return new Sample(pixels, (byte)(i % 10));
        }).ToArray();
        return new DataSplit(Make(100, 0), Make(20, 0.4f), "train-validation-only");
    }

    private static ExperimentConfig Config => new(Seed: 42, Resolution: 4, TrainCount: 100,
        ValidationCount: 20, Population: 12, BatchSize: 30, BaselineHidden: 0, BaselineEpochs: 1,
        Limits: new GraphLimits(3, 12, 100));

    [Theory]
    [InlineData(0.3)]
    [InlineData(0.75)]
    public void HardBatchPreservesUniformExamplesAndRanksOnlyTrainingPool(double fraction)
    {
        var data = Data();
        var state = Evolution.Advance(Evolution.Initialize(Config, data.Fingerprint), data, 1);
        var plain = Evolution.Batch(data.Train, 30, Config.Seed, 2);
        Assert.Equal(plain, Evolution.HardExampleBatch(data.Train, 30, Config.Seed, 2, state.Champion, 0));
        Assert.Equal(plain, Evolution.HardExampleBatch(data.Train, 30, Config.Seed, 2, null, 0.3));
        var pool = Evolution.Batch(data.Train, 60, Config.Seed, 2);
        int hardCount = (int)Math.Floor(30 * fraction);
        int uniformCount = 30 - hardCount;
        var hard = Evolution.HardExampleBatch(data.Train, 30, Config.Seed, 2, state.Champion, fraction);
        Assert.Equal(30, hard.Length);
        Assert.Equal(30, hard.Distinct().Count());
        Assert.Equal(plain.Take(uniformCount), hard.Take(uniformCount));
        Assert.All(hard, example => Assert.Contains(example, data.Train));
        Assert.DoesNotContain(hard, example => data.Validation.Contains(example));
        var model = new GraphEvaluator(state.Champion!.Genome);
        double Loss(Sample sample)
        {
            Span<float> logits = stackalloc float[Genome.Classes];
            model.Predict(sample.Pixels.Span, logits);
            return Scoring.CrossEntropy(logits, sample.Label);
        }
        Assert.Equal(pool.Skip(uniformCount).OrderByDescending(Loss).Take(hardCount), hard.Skip(uniformCount));
    }

    [Fact]
    public void MutationLadderUsesRefinementAndStagnationFromCheckpointWithoutExtraState()
    {
        var basis = new MutationSettings(0.08f, 0.28f);
        Assert.Same(basis, Evolution.MutationForChild(basis, false, 10000, 0));
        Assert.Equal(new[] { 0.04f, 0.04f, 0.04f, 0.08f },
            Enumerable.Range(0, 4).Select(i => Evolution.MutationForChild(basis, true, 4999, i).WeightStep));
        Assert.Equal(new[] { 0.04f, 0.08f, 0.08f, 0.16f },
            Enumerable.Range(0, 4).Select(i => Evolution.MutationForChild(basis, true, 5000, i).WeightStep));
    }

    [Fact]
    public void AccuracyFirstCannotSacrificeCorrectExamplesForGraphSizeOrLoss()
    {
        var data = Data();
        var state = Evolution.Advance(Evolution.Initialize(Config, data.Fingerprint), data, 1);
        Champion baseline = state.Champion!;
        Champion better = baseline with
        {
            Validation = baseline.Validation with { Correct = baseline.Validation.Correct + 1, Loss = baseline.Validation.Loss + 10 },
            ActiveLinks = baseline.ActiveLinks + 100
        };
        Assert.True(Evolution.PreferChampion(better, baseline, Config with { AccuracyFirstChampion = true }));
        Assert.False(Evolution.PreferChampion(better, baseline, Config));
        Assert.False(Evolution.PreferChampion(baseline, better, Config with { AccuracyFirstChampion = true }));
    }

    [Theory]
    [InlineData(0.25, false, false)]
    [InlineData(0.75, false, false)]
    [InlineData(0, true, false)]
    [InlineData(0, false, true)]
    public void ResearchForksResumeExactlyAcrossWorkerCounts(double hard, bool adaptive, bool accuracy)
    {
        var config = Config with { HardExampleFraction = hard, AdaptiveMutation = adaptive, AccuracyFirstChampion = accuracy };
        var data = Data();
        var uninterrupted = Evolution.Initialize(config, data.Fingerprint);
        for (int i = 0; i < 3; i++) uninterrupted = Evolution.Advance(uninterrupted, data, 1);
        string path = Path.Combine(Path.GetTempPath(), Guid.NewGuid() + ".json");
        try
        {
            CheckpointStore.Save(path, uninterrupted);
            var resumed = CheckpointStore.Load(path);
            for (int i = 0; i < 5; i++)
            {
                uninterrupted = Evolution.Advance(uninterrupted, data, 1);
                resumed = Evolution.Advance(resumed, data, 4);
            }
            string Canon(object v) => JsonSerializer.Serialize(v, CheckpointStore.Json);
            Assert.Equal(Canon(uninterrupted.Population), Canon(resumed.Population));
            Assert.Equal(Canon(uninterrupted.Champion!), Canon(resumed.Champion!));
            Assert.Equal(config, resumed.Config);
        }
        finally { File.Delete(path); }
    }

    // Independent, topological scalar reference with the historical ordered sum.
    // All nodes, including disconnected nodes, get a value; reachability pruning
    // therefore cannot mask a numeric difference on outputs.
    [Fact]
    public void OptimizedSumKernelMatchesScalarReferenceBitForBit()
    {
        var random = new RandomSource(77);
        var limits = new GraphLimits(12, 100, 1000);
        var setting = new MutationSettings(0.22f, 0.8f, HiddenActivation: Activation.Sigmoid);
        var genome = GenomeEvolution.Create(784, limits, ref random);
        for (int k = 0; k < 4000; k++) genome = GenomeEvolution.Mutate(genome, limits, ref random, setting);
        var evaluator = new GraphEvaluator(genome);
        var actual = new float[10];
        for (int image = 0; image < 200; image++)
        {
            var input = new float[784];
            for (int i = 0; i < input.Length; i++) input[i] = random.Unit();
            evaluator.Predict(input, actual);
            var values = new Dictionary<int, float>();
            foreach (var node in genome.Nodes)
            {
                float sum = node.Bias;
                foreach (var link in node.Inputs)
                {
                    float value = link.Source < 784 ? input[link.Source] : values[link.Source];
                    float weighted = value * link.Weight;
                    sum += weighted;
                }
                float z = Math.Clamp(sum, -32f, 32f);
                values[node.Id] = node.Activation == Activation.Sigmoid ? 1 / (1 + MathF.Exp(-z)) : z;
            }
            Assert.Equal(Enumerable.Range(784, 10).Select(i => BitConverter.SingleToInt32Bits(values[i])),
                actual.Select(BitConverter.SingleToInt32Bits));
        }
    }
}

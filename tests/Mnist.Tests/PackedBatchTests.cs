using System.Collections.Immutable;
using System.Text.Json;
using Mnist.Core;
using Xunit;

namespace Mnist.Tests;

public sealed class PackedBatchTests
{
    [Theory]
    [InlineData(1)]
    [InlineData(13)]
    [InlineData(31)]
    [InlineData(128)]
    public void PackedScoresAndRankingMatchScalarExactlyIncludingTailAndNonSumFallback(int size)
    {
        var random = new RandomSource(123);
        var limits = new GraphLimits(8, 100, 900);
        var population = ImmutableArray.CreateBuilder<Genome>();
        for (int i = 0; i < 10; i++)
        {
            var g = GenomeEvolution.Create(784, limits, ref random);
            var options = new MutationSettings(ExtendedActivations: true,
                EvolveAggregation: i % 2 == 0, ExtendedAggregations: i % 2 == 0);
            for (int n = 0; n < 500; n++) g = GenomeEvolution.Mutate(g, limits, ref random, options);
            population.Add(g);
        }
        Sample[] samples = new Sample[size];
        for (int i = 0; i < size; i++)
        {
            var pixels = new float[784];
            for (int j = 0; j < pixels.Length; j++) pixels[j] = random.Unit();
            samples[i] = new Sample(pixels, (byte)(i % 10));
        }
        var genomes = population.ToImmutable();
        var expected = Evolution.EvaluatePopulation(genomes, samples, 1);
        var actual = Evolution.EvaluatePopulation(genomes, samples, 4, packedBatch: true);
        Assert.Equal(expected, actual);
        Assert.Equal(Evolution.Rank(expected, 1e-5), Evolution.Rank(actual, 1e-5));
    }

    [Fact]
    public void RuntimeSwitchPreservesCheckpointPopulationChampionAndReports()
    {
        Sample[] Make(int count) => Enumerable.Range(0, count).Select(i =>
        {
            var input = new float[784];
            input[i % 10] = 1;
            input[12] = i / 1000f;
            return new Sample(input, (byte)(i % 10));
        }).ToArray();
        var data = new DataSplit(Make(60), Make(20), "fixture");
        var config = new ExperimentConfig(Seed: 77, Resolution: 28, TrainCount: 60, ValidationCount: 20,
            Population: 12, BatchSize: 31, Limits: new GraphLimits(8, 50, 500),
            Mutation: new MutationSettings(HiddenActivation: Activation.Sigmoid));
        var state = Evolution.Initialize(config, data.Fingerprint);
        for (int i = 0; i < 4; i++) state = Evolution.Advance(state, data, 1);
        string file = Path.Combine(Path.GetTempPath(), Guid.NewGuid() + ".json");
        try
        {
            CheckpointStore.Save(file, state);
            var resumed = CheckpointStore.Load(file);
            for (int i = 0; i < 10; i++)
            {
                state = Evolution.Advance(state, data, 1);
                resumed = Evolution.Advance(resumed, data, 4, packedBatch: true);
            }
            string Canon(object o) => JsonSerializer.Serialize(o, CheckpointStore.Json);
            Assert.Equal(Canon(state.Population), Canon(resumed.Population));
            Assert.Equal(Canon(state.Champion!), Canon(resumed.Champion!));
            Assert.Equal(Canon(state.Latest! with { Seconds = 0, CumulativeEvolutionSeconds = null, WallSeconds = null }),
                Canon(resumed.Latest! with { Seconds = 0, CumulativeEvolutionSeconds = null, WallSeconds = null }));
            Assert.Equal(config, resumed.Config);
        }
        finally { File.Delete(file); }
    }

    [Fact]
    public void PackingCancellationCannotAdvanceOriginalState()
    {
        var config = new ExperimentConfig(Resolution: 28, TrainCount: 20, ValidationCount: 10,
            Population: 8, BatchSize: 13, Limits: new GraphLimits(2, 10, 100));
        var examples = Enumerable.Range(0, 20).Select(i => new Sample(new float[784], (byte)(i % 10))).ToArray();
        var split = new DataSplit(examples, examples[..10], "fixture");
        var state = Evolution.Initialize(config, split.Fingerprint);
        using var cts = new CancellationTokenSource();
        cts.Cancel();
        Assert.ThrowsAny<OperationCanceledException>(() => Evolution.Advance(state, split, 2, cts.Token, packedBatch: true));
        Assert.Equal(0, state.NextGeneration);
    }
}

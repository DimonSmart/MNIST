using System.Text.Json;
using Mnist.Core;
using Xunit;

namespace Mnist.Tests;

public sealed class LocalityTests
{
    [Fact]
    public void LocalityInitializationAddsNearbyLinksWithoutExcludingGlobalLinks()
    {
        var limits = new GraphLimits(InitialFanIn: 32, MaxFanIn: 128);
        static (int Nearby, int Far) Measure(GraphLimits limits, int radius)
        {
            int nearby = 0, far = 0;
            static int Distance(int a, int b) => Math.Max(Math.Abs(a / 28 - b / 28), Math.Abs(a % 28 - b % 28));
            for (ulong seed = 0; seed < 30; seed++)
            {
                var rng = new RandomSource(seed);
                Genome g = GenomeEvolution.Create(784, limits, ref rng, radius);
                g.Validate(limits.MaxHidden, limits.MaxLinks, limits.FanInLimit);
                foreach (Neuron n in g.Nodes)
                {
                    for (int i = 1; i < n.Inputs.Length; i++)
                    {
                        int distance = n.Inputs.Take(i).Min(p => Distance(p.Source, n.Inputs[i].Source));
                        if (distance <= 2) nearby++;
                        else if (distance > 4) far++;
                    }
                }
            }
            return (nearby, far);
        }
        var uniform = Measure(limits, 0);
        var local = Measure(limits, 2);
        Assert.True(local.Nearby > uniform.Nearby * 1.3, $"local={local.Nearby}, uniform={uniform.Nearby}");
        Assert.True(local.Far > 100, $"far={local.Far}");
    }

    [Fact]
    public void LocalityMutationsAreDeterministicAndPreserveDag()
    {
        var limits = new GraphLimits(InitialFanIn: 8, MaxHidden: 32, MaxLinks: 512, MaxFanIn: 32);
        var rngA = new RandomSource(42);
        var rngB = new RandomSource(42);
        Genome a = GenomeEvolution.Create(784, limits, ref rngA, 4);
        Genome b = GenomeEvolution.Create(784, limits, ref rngB, 4);
        var settings = MutationSettings.Default with { LocalRadius = 4, StructureRate = 1 };
        bool hidden = false, added = false;
        for (int i = 0; i < 500; i++)
        {
            int links = a.LinkCount;
            a = GenomeEvolution.Mutate(a, limits, ref rngA, settings);
            b = GenomeEvolution.Mutate(b, limits, ref rngB, settings);
            a.Validate(limits.MaxHidden, limits.MaxLinks, limits.FanInLimit);
            Assert.Equal(JsonSerializer.Serialize(a, CheckpointStore.Json), JsonSerializer.Serialize(b, CheckpointStore.Json));
            hidden |= a.HiddenCount > 0;
            added |= a.LinkCount > links;
        }
        Assert.True(hidden && added);
    }

    [Fact]
    public void ExplicitZeroRadiusPreservesOldSequenceAndSettingsRoundTrip()
    {
        var limits = new GraphLimits(InitialFanIn: 4);
        var rngA = new RandomSource(42);
        var rngB = new RandomSource(42);
        Genome a = GenomeEvolution.Create(16, limits, ref rngA);
        Genome b = GenomeEvolution.Create(16, limits, ref rngB, 0);
        for (int i = 0; i < 25; i++)
        {
            a = GenomeEvolution.Mutate(a, limits, ref rngA);
            b = GenomeEvolution.Mutate(b, limits, ref rngB, MutationSettings.Default with { LocalRadius = 0 });
        }
        Assert.Equal(JsonSerializer.Serialize(a, CheckpointStore.Json), JsonSerializer.Serialize(b, CheckpointStore.Json));
        Assert.Equal(rngA.NextUInt64(), rngB.NextUInt64());
        Assert.Equal(0, JsonSerializer.Deserialize<MutationSettings>("{}", CheckpointStore.Json)!.LocalRadius);
        var local = MutationSettings.Default with { LocalRadius = 2 };
        Assert.Equal(local, JsonSerializer.Deserialize<MutationSettings>(JsonSerializer.Serialize(local, CheckpointStore.Json), CheckpointStore.Json));
        Assert.Throws<ArgumentException>(() => (new ExperimentConfig(Features: InputFeatureMode.Hog, Mutation: local)).Validate());
    }
    [Fact]
    public void TranslationUsesZeroPaddingWithoutWraparound()
    {
        var sample = new Sample(new float[] { 1, 2, 3, 4, 5, 6, 7, 8, 9 }, 7);
        Assert.Equal(new float[] { 0, 0, 0, 0, 1, 2, 0, 4, 5 },
            PixelTranslation.Shift(sample, 3, 1, 1).Pixels.ToArray());
        var shifted = PixelTranslation.Shift(sample, 3, -1, 0);
        Assert.Equal(new float[] { 2, 3, 0, 5, 6, 0, 8, 9, 0 }, shifted.Pixels.ToArray());
        Assert.Equal((byte)7, shifted.Label);
    }
}

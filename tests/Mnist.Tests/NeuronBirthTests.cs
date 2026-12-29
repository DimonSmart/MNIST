using System.Text.Json;
using Mnist.Core;
using Xunit;

namespace Mnist.Tests;

public sealed class NeuronBirthTests
{
    [Fact]
    public void ParallelBirthRetainsExistingEdgesAndStartsWithSmallContribution()
    {
        var limits = new GraphLimits(InitialFanIn: 3, MaxHidden: 10, MaxLinks: 100, MaxFanIn: 8);
        var random = new RandomSource(42);
        var genome = GenomeEvolution.Create(16, limits, ref random);
        var settings = new MutationSettings(StructureRate: 1, HiddenActivation: Activation.Sigmoid,
            BirthMode: NeuronBirthMode.Parallel);
        int births = 0;
        for (int i = 0; i < 500; i++)
        {
            var child = GenomeEvolution.Mutate(genome, limits, ref random, settings);
            child.Validate(limits.MaxHidden, limits.MaxLinks, limits.FanInLimit);
            if (child.HiddenCount == 0) continue;
            births++;
            var added = child.Nodes[0];
            Assert.Equal(Activation.Sigmoid, added.Activation);
            Assert.InRange(added.Inputs.Length, 2, 8);
            var target = Assert.Single(child.Nodes.Skip(1).Where(n => n.Inputs.Any(l => l.Source == added.Id)));
            Assert.InRange(Math.Abs(Assert.Single(target.Inputs.Where(l => l.Source == added.Id)).Weight), 0, 0.02f);
            foreach (var original in genome.Nodes)
            {
                var actual = child.Nodes.Single(n => n.Id == original.Id);
                Assert.Equal(original.Inputs.Select(l => l.Source), actual.Inputs.Where(l => l.Source != added.Id).Select(l => l.Source));
            }
        }
        Assert.True(births > 0);
    }

    [Theory]
    [InlineData(3, 32)]
    [InlineData(4, 30)]
    [InlineData(5, 80)]
    public void ParallelBirthRespectsCaps(int fanIn, int links)
    {
        var limits = new GraphLimits(3, 10, links, fanIn);
        var random = new RandomSource(84);
        var genome = GenomeEvolution.Create(16, limits, ref random);
        for (int i = 0; i < 1000; i++)
        {
            genome = GenomeEvolution.Mutate(genome, limits, ref random, new MutationSettings(BirthMode: NeuronBirthMode.Parallel));
            genome.Validate(limits.MaxHidden, limits.MaxLinks, limits.FanInLimit);
        }
    }

    [Fact]
    public void BirthModeRoundTripsAndOldConfigurationsDefaultToSplit()
    {
        var old = JsonSerializer.Deserialize<MutationSettings>("{}", CheckpointStore.Json)!;
        Assert.Equal(NeuronBirthMode.SplitLink, old.BirthMode);
        var settings = new MutationSettings(BirthMode: NeuronBirthMode.Parallel);
        Assert.Equal(settings, JsonSerializer.Deserialize<MutationSettings>(JsonSerializer.Serialize(settings, CheckpointStore.Json), CheckpointStore.Json));
        Assert.Throws<ArgumentException>(() => new MutationSettings(BirthMode: (NeuronBirthMode)123).Validate());
    }
}

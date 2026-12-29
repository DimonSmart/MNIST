using Mnist.Core;
using Xunit;

namespace Mnist.Tests;

public sealed class FanInTests
{
    [Fact]
    public void FanInLimitConstrainsAllNeuronsAndMutations()
    {
        var limits = new GraphLimits(InitialFanIn: 3, MaxHidden: 24, MaxLinks: 150, MaxFanIn: 4);
        var random = new RandomSource(432);
        var genome = GenomeEvolution.Create(16, limits, ref random);
        bool hasCap = false, hasHidden = false;
        for (int i = 0; i < 3000; i++)
        {
            genome = GenomeEvolution.Mutate(genome, limits, ref random);
            genome.Validate(limits.MaxHidden, limits.MaxLinks, limits.FanInLimit);
            Assert.All(genome.Nodes, n => Assert.InRange(n.Inputs.Length, 1, 4));
            hasCap |= genome.Nodes.Any(n => n.Inputs.Length == 4);
            hasHidden |= genome.HiddenCount > 0;
        }
        Assert.True(hasCap && hasHidden);
        Assert.Throws<ArgumentException>(() => new GraphLimits(InitialFanIn: 8, MaxFanIn: 4).Validate(16));
    }

    [Fact]
    public void ValidatorRejectsAnOversizedNeuron()
    {
        var random = new RandomSource(10);
        Genome genome = GenomeEvolution.Create(16, new GraphLimits(InitialFanIn: 8), ref random);
        Assert.Throws<InvalidDataException>(() => genome.Validate(maxFanIn: 7));
    }
}

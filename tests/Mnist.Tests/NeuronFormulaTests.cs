using System.Collections.Immutable;
using Mnist.Core;
using Xunit;

namespace Mnist.Tests;

public sealed class NeuronFormulaTests
{
    [Theory]
    [InlineData(Aggregation.Sum, -1.5f)]
    [InlineData(Aggregation.Mean, -0.5f)]
    [InlineData(Aggregation.Max, 1.5f)]
    [InlineData(Aggregation.Min, -2.5f)]
    public void AggregationCombinesSignedProductsThenAddsBias(Aggregation aggregation, float expected)
    {
        // Weighted products 1 and -3, bias 0.5.
        var node = new Neuron(12, 0.5f, Activation.Linear,
            [new Link(0, 2), new Link(1, -3)], aggregation);
        Assert.Equal(expected, Evaluate(node, [0.5f, 1]), 5);
    }

    [Theory]
    [InlineData(Activation.Linear, -2f)]
    [InlineData(Activation.Relu, 0f)]
    [InlineData(Activation.Tanh, -0.96402758f)]
    [InlineData(Activation.LeakyRelu, -0.2f)]
    [InlineData(Activation.Softsign, -0.66666667f)]
    [InlineData(Activation.Sigmoid, 0.11920292f)]
    public void ActivationActsOnBiasedAggregate(Activation activation, float expected)
    {
        var node = new Neuron(12, -1, activation, [new Link(0, -2), new Link(1, -2)], Aggregation.Mean);
        Assert.Equal(expected, Evaluate(node, [0.5f, 0.5f]), 5);
    }

    [Fact]
    public void PreActivationIsBounded()
    {
        var node = new Neuron(12, 8, Activation.Linear, [new Link(0, 8)]);
        Assert.Equal(32, Evaluate(node, [8, 0]));
    }

    [Theory]
    [InlineData(Activation.Sigmoid, Aggregation.Mean)]
    [InlineData(Activation.LeakyRelu, Aggregation.Min)]
    public void FixedFormulaSurvivesMutation(Activation activation, Aggregation aggregation)
    {
        var limits = new GraphLimits(3, 10, 100);
        var random = new RandomSource(42);
        var settings = new MutationSettings(HiddenActivation: activation, HiddenAggregation: aggregation);
        Genome genome = GenomeEvolution.Create(16, limits, ref random);
        bool hasHidden = false;
        for (int i = 0; i < 1000; i++)
        {
            genome = GenomeEvolution.Mutate(genome, limits, ref random, settings);
            genome.Validate(limits.MaxHidden, limits.MaxLinks);
            hasHidden |= genome.HiddenCount > 0;
            Assert.All(genome.Nodes.Take(genome.HiddenCount), n =>
            {
                Assert.Equal(activation, n.Activation);
                Assert.Equal(aggregation, n.Aggregation);
            });
            Assert.All(genome.Nodes.Skip(genome.HiddenCount), n =>
            {
                Assert.Equal(Activation.Linear, n.Activation);
                Assert.Equal(Aggregation.Sum, n.Aggregation);
            });
        }
        Assert.True(hasHidden);
    }

    [Fact]
    public void MixedFormulaCanEvolveBothProperties()
    {
        var limits = new GraphLimits(3, 20, 200);
        var random = new RandomSource(21);
        var settings = new MutationSettings(ExtendedActivations: true, EvolveAggregation: true);
        Genome genome = GenomeEvolution.Create(16, limits, ref random);
        var activations = new HashSet<Activation>();
        var aggregations = new HashSet<Aggregation>();
        for (int i = 0; i < 3000; i++)
        {
            genome = GenomeEvolution.Mutate(genome, limits, ref random, settings);
            genome.Validate(limits.MaxHidden, limits.MaxLinks);
            foreach (var n in genome.Nodes.Take(genome.HiddenCount))
            {
                activations.Add(n.Activation); aggregations.Add(n.Aggregation);
            }
        }
        Assert.Equal(6, activations.Count);
        Assert.Equal(4, aggregations.Count);
    }

    private static float Evaluate(Neuron hidden, float[] input)
    {
        var nodes = ImmutableArray.Create(hidden).AddRange(Enumerable.Range(2, 10)
            .Select(id => new Neuron(id, 0, Activation.Linear, [new Link(hidden.Id, 1)])));
        var evaluator = new GraphEvaluator(new Genome(2, 13, nodes));
        var logits = new float[10];
        evaluator.Predict(input, logits);
        return logits[0];
    }
}

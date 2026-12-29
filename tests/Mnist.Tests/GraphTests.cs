using System.Collections.Immutable;
using System.Text.Json;
using Mnist.Core;
using Xunit;

namespace Mnist.Tests;

public sealed class GraphTests
{
    private static Neuron Node(int id, Activation activation, float bias, params Link[] links) =>
        new(id, bias, activation, ImmutableArray.CreateRange(links));

    private static Genome Graph()
    {
        const int inputs = 4;
        var nodes = new List<Neuron>
        {
            Node(14, Activation.Linear, 1, new Link(0, 2), new Link(1, -1)),
            Node(15, Activation.Relu, 0, new Link(14, 1), new Link(2, 1)),
            Node(16, Activation.Tanh, 0, new Link(3, 5)), // disconnected
            Node(4, Activation.Linear, -1, new Link(15, 2), new Link(0, 1))
        };
        nodes.AddRange(Enumerable.Range(5, 9).Select(i => Node(i, Activation.Linear, 0, new Link(14, 1))));
        return new Genome(inputs, 17, nodes.ToImmutableArray());
    }

    [Fact]
    public void ReachableGraphWithSharedDependenciesAndSkipLinkIsEvaluatedOnce()
    {
        var evaluator = new GraphEvaluator(Graph());
        Assert.Equal(12, evaluator.ActiveNeurons);
        Assert.Equal(15, evaluator.ActiveLinks);
        var logits = new float[10];
        evaluator.Predict([1, 0.5f, 0.5f, 1], logits);
        Assert.Equal(6, logits[0]);
        Assert.All(logits.Skip(1), value => Assert.Equal(2.5f, value));
        evaluator.Predict([0, 1, 0, 0], logits);
        Assert.Equal(-1, logits[0]);
        Assert.All(logits.Skip(1), value => Assert.Equal(0, value));
        evaluator.Predict([1, 0.5f, 0.5f, 0], logits);
        Assert.Equal(6, logits[0]);
    }

    [Theory]
    [InlineData(14)] // self
    [InlineData(15)] // forward or cycle
    [InlineData(4)]  // output source
    [InlineData(99)] // absent
    public void InvalidDependencyFailsBeforeInference(int source)
    {
        var graph = Graph();
        graph = graph with { Nodes = graph.Nodes.SetItem(0, Node(14, Activation.Linear, 0, new Link(source, 1))) };
        Assert.Throws<InvalidDataException>(() => new GraphEvaluator(graph));
    }

    [Fact]
    public void DuplicateLinkAndNonFiniteWeightAreRejected()
    {
        var graph = Graph();
        Assert.Throws<InvalidDataException>(() => new GraphEvaluator(graph with
        { Nodes = graph.Nodes.SetItem(0, Node(14, Activation.Linear, 0, new Link(0, 1), new Link(0, 2))) }));
        Assert.Throws<InvalidDataException>(() => new GraphEvaluator(graph with
        { Nodes = graph.Nodes.SetItem(0, Node(14, Activation.Linear, 0, new Link(0, float.NaN))) }));
    }

    [Fact]
    public void MutationPreservesParentsAndGraphInvariants()
    {
        var limits = new GraphLimits(InitialFanIn: 3, MaxHidden: 10, MaxLinks: 80);
        var random = new RandomSource(42);
        Genome original = GenomeEvolution.Create(16, limits, ref random), current = original;
        string originalSnapshot = JsonSerializer.Serialize(original, CheckpointStore.Json);
        bool grew = false, shrank = false, addedEdge = false, removedEdge = false;
        for (int i = 0; i < 2000; i++)
        {
            string snapshot = JsonSerializer.Serialize(current, CheckpointStore.Json);
            Genome next = GenomeEvolution.Mutate(current, limits, ref random);
            next.Validate(limits.MaxHidden, limits.MaxLinks);
            Assert.Equal(snapshot, JsonSerializer.Serialize(current, CheckpointStore.Json));
            if (next.HiddenCount > current.HiddenCount) grew = true;
            if (next.HiddenCount < current.HiddenCount) shrank = true;
            if (next.LinkCount > current.LinkCount) addedEdge = true;
            if (next.LinkCount < current.LinkCount) removedEdge = true;
            _ = new GraphEvaluator(next);
            current = next;
        }
        Assert.Equal(originalSnapshot, JsonSerializer.Serialize(original, CheckpointStore.Json));
        Assert.True(grew && shrank && addedEdge && removedEdge);
    }

    [Fact]
    public void DeepFeedForwardChainNeedsNoTicks()
    {
        var nodes = new List<Neuron>();
        for (int i = 0; i < 50; i++)
            nodes.Add(Node(11 + i, Activation.Linear, 0, new Link(i == 0 ? 0 : 10 + i, 1)));
        for (int i = 0; i < 10; i++) nodes.Add(Node(1 + i, Activation.Linear, 0, new Link(60, i == 0 ? 1 : -1)));
        var graph = new GraphEvaluator(new Genome(1, 61, nodes.ToImmutableArray()));
        var logits = new float[10];
        graph.Predict([1], logits);
        Assert.Equal(1, logits[0]);
        Assert.All(logits.Skip(1), x => Assert.Equal(-1, x));
    }
}

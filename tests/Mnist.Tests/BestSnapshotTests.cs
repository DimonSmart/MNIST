using System.Collections.Immutable;
using System.Xml.Linq;
using Mnist.Core;
using Xunit;

namespace Mnist.Tests;

public sealed class BestSnapshotTests : IDisposable
{
    private readonly string _directory = Path.Combine(Path.GetTempPath(), "mnist-best-" + Guid.NewGuid().ToString("N"));
    private sealed class ManualClock : TimeProvider
    {
        private long _ticks;
        public override long TimestampFrequency => TimeSpan.TicksPerSecond;
        public override long GetTimestamp() => _ticks;
        public void Advance(int seconds) => _ticks += TimeSpan.FromSeconds(seconds).Ticks;
    }

    private static Neuron Node(int id, Activation activation, params Link[] inputs) =>
        new(id, 0, activation, ImmutableArray.CreateRange(inputs));

    private static Champion Candidate(int generation, double loss)
    {
        var nodes = new List<Neuron>
        {
            Node(14, Activation.Sigmoid, new Link(0, -2), new Link(1, 1)),
            Node(15, Activation.Relu, new Link(14, 1)),
            Node(16, Activation.Tanh, new Link(3, 5)), // disconnected: not executed
            Node(4, Activation.Linear, new Link(15, 2), new Link(0, 0.1f))
        };
        nodes.AddRange(Enumerable.Range(5, 9).Select(i => Node(i, Activation.Linear, new Link(14, 1))));
        var genome = new Genome(4, 17, nodes.ToImmutableArray());
        var evaluator = new GraphEvaluator(genome);
        int[] confusion = new int[100]; confusion[0] = 10;
        return new Champion(genome, Metrics.FromConfusion(confusion, loss), generation,
            evaluator.ActiveNeurons, evaluator.ActiveLinks);
    }

    [Fact]
    public void WritesLatestImprovementAfterOneMinuteWithoutRestartingWindow()
    {
        var clock = new ManualClock();
        var writer = new BestSnapshotWriter(_directory, new ExperimentConfig(Resolution: 2), visualize: true, clock);
        string file = Path.Combine(_directory, "best.json"), svg = Path.Combine(_directory, "best-network.svg");
        writer.Observe(Candidate(1, 1));
        clock.Advance(59);
        writer.Observe(Candidate(2, 0.5));
        Assert.False(File.Exists(file));
        Assert.False(File.Exists(svg));
        clock.Advance(1);
        writer.Observe(Candidate(2, 0.5));
        Assert.Equal(2, BestSnapshotWriter.Read(file).Generation);
        Assert.Contains("generation 2", File.ReadAllText(svg), StringComparison.OrdinalIgnoreCase);
        var original = File.ReadAllText(file);
        clock.Advance(60);
        writer.Observe(Candidate(3, 0.7)); // worse, even though generation is newer
        Assert.Equal(original, File.ReadAllText(file));
        writer.Observe(Candidate(4, 0.4));
        writer.Flush(); // short run, cancellation or timed completion
        Assert.Equal(4, BestSnapshotWriter.Read(file).Generation);
        Assert.Contains("generation 4", File.ReadAllText(svg), StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void ResumeNeverDowngradesBestIfTheCheckpointIsOlder()
    {
        var config = new ExperimentConfig(Resolution: 2);
        var writer = new BestSnapshotWriter(_directory, config);
        writer.Observe(Candidate(20, 0.1));
        writer.Flush();
        string svg = Path.Combine(_directory, "best-network.svg");
        Assert.False(File.Exists(svg));

        var resumed = new BestSnapshotWriter(_directory, config, visualize: true);
        resumed.Observe(Candidate(10, 0.2));
        resumed.Flush();
        Assert.Equal(20, BestSnapshotWriter.Read(Path.Combine(_directory, "best.json")).Generation);
        Assert.Contains("generation 20", File.ReadAllText(svg), StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void GraphMatchesCompiledReachableNetworkAndAllExactWeights()
    {
        var champion = Candidate(5, 0.5);
        var root = XDocument.Parse(NetworkGraph.RenderSvg(champion)).Root!;
        XNamespace svg = "http://www.w3.org/2000/svg";
        var nodes = root.Elements(svg + "g").Where(n => n.Attribute("data-kind") != null).ToArray();
        var edges = root.Descendants(svg + "path").ToArray();
        Assert.Equal(champion.ActiveNeurons, nodes.Count(n => (string?)n.Attribute("data-kind") != "input"));
        Assert.Equal(champion.ActiveLinks, edges.Length);
        Assert.Equal(10, nodes.Count(n => (string?)n.Attribute("data-kind") == "output"));
        Assert.DoesNotContain(nodes, n => (int?)n.Attribute("data-id") == 16 || (int?)n.Attribute("data-id") == 3);
        var rank = nodes.ToDictionary(n => (int)n.Attribute("data-id")!, n => (int)n.Attribute("data-rank")!);
        Assert.All(edges, e => Assert.True(rank[(int)e.Attribute("data-source")!] < rank[(int)e.Attribute("data-target")!]));
        var expectedLinks = champion.Genome.Nodes.Where(n => rank.ContainsKey(n.Id)).SelectMany(n => n.Inputs.Select(l => (l.Source, n.Id, l.Weight)));
        var actualLinks = edges.Select(e => ((int)e.Attribute("data-source")!, (int)e.Attribute("data-target")!, (float)e.Attribute("data-weight")!));
        Assert.Equal(expectedLinks.ToArray(), actualLinks.ToArray());
        Assert.Contains(edges, e => (float)e.Attribute("data-weight")! < 0 && e.Attribute("stroke-dasharray") != null);
    }

    [Fact]
    public void HiddenPathsOnlyOmitsDirectInputToOutputAndKeepsOtherEdges()
    {
        var champion = Candidate(5, 0.5);
        var root = XDocument.Parse(NetworkGraph.RenderSvg(champion, hideDirect: true)).Root!;
        XNamespace svg = "http://www.w3.org/2000/svg";
        var edges = root.Descendants(svg + "path").ToArray();
        Assert.Equal(champion.ActiveLinks - 1, edges.Length);
        Assert.DoesNotContain(edges, e => (int)e.Attribute("data-source")! < 4 && (int)e.Attribute("data-target")! < 14);
        Assert.Contains(edges, e => (int)e.Attribute("data-source")! == 14 && (int)e.Attribute("data-target")! == 15);
        Assert.Contains(edges, e => (int)e.Attribute("data-source")! == 15 && (int)e.Attribute("data-target")! == 4);
        Assert.Contains("1 direct input", root.Value);
        Assert.Equal(10, root.Elements(svg + "g").Count(n => (string?)n.Attribute("data-kind") == "output"));
        // The nine rank-skipping links from N14 travel through distinct free
        // lanes, rather than disappearing behind N15 or looking like a branch.
        var skipLanes = edges.Where(e => (int)e.Attribute("data-source")! == 14 && (int)e.Attribute("data-target")! < 14)
            .Select(e => ((string)e.Attribute("d")!).Split(" L")[1].Split(" C")[0]).ToArray();
        Assert.Equal(9, skipLanes.Length);
        Assert.Equal(9, skipLanes.Distinct().Count());
    }

    [Fact]
    public void HiddenPathsOnlyHandlesPurelyLinearNetwork()
    {
        var random = new RandomSource(42);
        var genome = GenomeEvolution.Create(4, new GraphLimits(InitialFanIn: 2), ref random);
        var champion = Candidate(1, 0.9) with { Genome = genome, ActiveNeurons = 10, ActiveLinks = 20 };
        var root = XDocument.Parse(NetworkGraph.RenderSvg(champion, hideDirect: true)).Root!;
        XNamespace svg = "http://www.w3.org/2000/svg";
        Assert.Empty(root.Descendants(svg + "path"));
        Assert.Equal(10, root.Elements(svg + "g").Count(n => (string?)n.Attribute("data-kind") == "output"));
        Assert.Contains("20 direct input", root.Value);
    }

    public void Dispose()
    {
        if (Directory.Exists(_directory)) Directory.Delete(_directory, recursive: true);
    }
}

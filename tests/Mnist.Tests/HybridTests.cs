using System.Collections.Immutable;
using System.Text.Json;
using Mnist.Core;
using Xunit;

namespace Mnist.Tests;

public sealed class HybridTests
{
    private static Genome Graph(Activation activation = Activation.Tanh, Aggregation aggregation = Aggregation.Sum)
    {
        const int inputs = 2;
        var nodes = new List<Neuron>
        {
            new(12, -.3f, activation, ImmutableArray.Create(new Link(0,.8f), new Link(1,-.2f)), aggregation),
            new(13, .15f, Activation.Sigmoid, ImmutableArray.Create(new Link(12,.6f), new Link(1,.4f))),
            new(14, .2f, Activation.Linear, ImmutableArray.Create(new Link(1,.5f))) // unreachable
        };
        nodes.AddRange(Enumerable.Range(0,10).Select(d => new Neuron(d+inputs, .01f*d, Activation.Linear,
            ImmutableArray.Create(new Link(13, .2f*(d-4)), new Link(12, .03f*d), new Link(0,.04f*d)))));
        return new Genome(inputs, 15, nodes.ToImmutableArray());
    }

    [Theory]
    [InlineData(Activation.Linear, Aggregation.Sum)]
    [InlineData(Activation.Tanh, Aggregation.Sum)]
    [InlineData(Activation.Relu, Aggregation.Sum)]
    [InlineData(Activation.LeakyRelu, Aggregation.Sum)]
    [InlineData(Activation.Softsign, Aggregation.Mean)]
    [InlineData(Activation.Sigmoid, Aggregation.Max)]
    [InlineData(Activation.Tanh, Aggregation.Min)]
    public void ForwardMatchesEvaluatorAndReverseGradientMatchesFiniteDifference(Activation activation, Aggregation aggregation)
    {
        var g = Graph(activation, aggregation);
        var trainer = new SparseAdam(g);
        var reference = new GraphEvaluator(g);
        float[] input = [.31f,.83f], a = new float[10], b = new float[10];
        trainer.Predict(input,a); reference.Predict(input,b); Assert.Equal(a,b);
        Assert.Equal(reference.ActiveNeurons,trainer.ActiveNeurons); Assert.Equal(reference.ActiveLinks,trainer.ActiveLinks);
        Assert.Equal(Scoring.CrossEntropy(b,7),trainer.Accumulate(input,7),9);
        var grads = trainer.MeanGradient();
        var parameters = new List<(int node,int link)>();
        for (int i=0;i<g.Nodes.Length;i++)
            if (i!=2) for (int j=0;j<g.Nodes[i].Inputs.Length;j++) parameters.Add((i,j));
        for (int i=0;i<g.Nodes.Length;i++) if (i!=2) parameters.Add((i,-1));
        Assert.Equal(parameters.Count,grads.Length);
        const float h=.001f;
        for (int k=0;k<parameters.Count;k++)
        {
            var (i,j)=parameters[k];
            double numerical=(Loss(Perturb(g,i,j,h))-Loss(Perturb(g,i,j,-h)))/(2*h);
            Assert.InRange(Math.Abs(grads[k]-numerical),0,0.0015+0.02*Math.Abs(numerical));
        }
        double Loss(Genome genome)
        {
            float[] logits=new float[10]; new GraphEvaluator(genome).Predict(input,logits);
            return Scoring.CrossEntropy(logits,7);
        }
    }

    private static Genome Perturb(Genome graph,int i,int j,float delta)
    {
        var node=graph.Nodes[i];
        if (j<0) node=node with { Bias=node.Bias+delta };
        else node=node with { Inputs=node.Inputs.SetItem(j,node.Inputs[j] with { Weight=node.Inputs[j].Weight+delta }) };
        return graph with { Nodes=graph.Nodes.SetItem(i,node) };
    }

    [Fact]
    public void AdamLearnsSimpleTaskAndResumeIsIdentical()
    {
        var nodes=Enumerable.Range(2,10).Select(i=>new Neuron(i,0,Activation.Linear,
            ImmutableArray.Create(new Link(0,0),new Link(1,0)))).ToImmutableArray();
        var g=new Genome(2,12,nodes);
        var trainer=new SparseAdam(g);
        for (int i=0;i<40;i++) Step(trainer);
        var resumed=new SparseAdam(trainer.Export(),trainer.Optimizer());
        for (int i=0;i<60;i++) {Step(trainer);Step(resumed);}
        Assert.Equal(JsonSerializer.Serialize(trainer.Export(),CheckpointStore.Json),
            JsonSerializer.Serialize(resumed.Export(),CheckpointStore.Json));
        float[] logits=new float[10];
        trainer.Predict([1,0],logits); Assert.Equal(0,Scoring.Predict(logits)); Assert.True(Scoring.CrossEntropy(logits,0)<.1);
        trainer.Predict([0,1],logits); Assert.Equal(1,Scoring.Predict(logits)); Assert.True(Scoring.CrossEntropy(logits,1)<.1);
        static void Step(SparseAdam t) { t.Accumulate([1,0],0); t.Accumulate([0,1],1); t.Apply(.1); }
    }

    [Fact]
    public void TrainingAndExpansionPreserveOriginalTopologyAndUnreachableCells()
    {
        var g=Graph();
        string original=JsonSerializer.Serialize(g,CheckpointStore.Json);
        var t=new SparseAdam(g);
        t.Accumulate([.2f,.5f],1);t.Apply(.01);
        var updated=t.Export();
        Assert.Equal(g.Nodes.Select(n=>n.Id),updated.Nodes.Select(n=>n.Id));
        for (int i=0;i<g.Nodes.Length;i++)
            Assert.Equal(g.Nodes[i].Inputs.Select(l=>l.Source),updated.Nodes[i].Inputs.Select(l=>l.Source));
        Assert.Equal(g.Nodes[2],updated.Nodes[2]);
        var expanded=HybridTopology.Expand(g,3,2,42);
        Assert.Equal(g.Nodes.Length+3,expanded.Nodes.Length);
        Assert.Equal(g.LinkCount+3*(2+10),expanded.LinkCount);
        Assert.Equal(new GraphEvaluator(g).ActiveNeurons+3,new GraphEvaluator(expanded).ActiveNeurons);
        var random=HybridTopology.Randomize(g,42);
        Assert.Equal(g.LinkCount,random.LinkCount);
        Assert.Equal(original,JsonSerializer.Serialize(g,CheckpointStore.Json));
        expanded.Validate();random.Validate();updated.Validate();
    }
    [Theory]
    [InlineData(.5, "magnitude")]
    [InlineData(.25, "magnitude")]
    [InlineData(.25, "random")]
    public void PruningIsDeterministicAndKeepsOnlyOriginalConnections(double fraction, string method)
    {
        var g = HybridTopology.Expand(Graph(), 8, 2, 42);
        string before = JsonSerializer.Serialize(g, CheckpointStore.Json);
        var a = HybridTopology.Prune(g, fraction, method, 100);
        var b = HybridTopology.Prune(g, fraction, method, 100);
        Assert.Equal(JsonSerializer.Serialize(a, CheckpointStore.Json), JsonSerializer.Serialize(b, CheckpointStore.Json));
        a.Validate();
        int cap = (int)Math.Floor(new GraphEvaluator(g).ActiveLinks * fraction);
        int actual = new GraphEvaluator(a).ActiveLinks;
        Assert.InRange(actual, 10, cap);
        Assert.Equal(a.LinkCount, actual); // newly unreachable hidden nodes were removed
        var old = g.Nodes.ToDictionary(n => n.Id);
        foreach (var n in a.Nodes)
        {
            Assert.Equal(old[n.Id].Bias, n.Bias);
            Assert.Equal(old[n.Id].Activation, n.Activation);
            foreach (var l in n.Inputs) Assert.Contains(l, old[n.Id].Inputs);
        }
        Assert.Equal(before, JsonSerializer.Serialize(g, CheckpointStore.Json));
        Assert.Same(g, HybridTopology.Prune(g, 1, method, 100));
        Assert.Throws<ArgumentException>(() => HybridTopology.Prune(g, .001, method, 100));
    }

}

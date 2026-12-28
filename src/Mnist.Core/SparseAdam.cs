using System.Collections.Immutable;

namespace Mnist.Core;

public sealed record AdamState(long Step, double[] First, double[] Second);

/// <summary>Reverse-mode differentiation on the exact reachable acyclic graph. Topology is immutable.</summary>
public sealed class SparseAdam : IClassifier
{
    private readonly record struct Node(int OriginalIndex, int Offset, int Length, Activation Activation, Aggregation Aggregation);
    private readonly Genome _original;
    private readonly Node[] _nodes;
    private readonly int[] _sources;
    // One weight per reachable connection, then one bias per reachable node.
    private readonly float[] _parameters;
    private readonly float[] _values, _raw;
    private readonly int[] _extrema;
    private readonly double[] _adjoint, _gradient, _first, _second;
    private long _step;
    private int _samples;

    public SparseAdam(Genome genome, AdamState? optimizer = null)
    {
        genome.Validate();
        _original = genome;
        var index = genome.Nodes.Select((n, i) => (n.Id, i)).ToDictionary(x => x.Id, x => x.i);
        var reachable = new bool[genome.Nodes.Length];
        for (int i = genome.HiddenCount; i < reachable.Length; i++) reachable[i] = true;
        for (int i = reachable.Length - 1; i >= 0; i--)
            if (reachable[i])
                foreach (var link in genome.Nodes[i].Inputs)
                    if (link.Source >= genome.InputCount) reachable[index[link.Source]] = true;
        var nodes = new List<Node>();
        var sources = new List<int>();
        var weights = new List<float>();
        var biases = new List<float>();
        var compiled = new Dictionary<int, int>();
        for (int i = 0; i < reachable.Length; i++)
        {
            if (!reachable[i]) continue;
            var node = genome.Nodes[i];
            nodes.Add(new Node(i, sources.Count, node.Inputs.Length, node.Activation, node.Aggregation));
            foreach (var link in node.Inputs)
            {
                sources.Add(link.Source < InputCount ? link.Source : InputCount + compiled[link.Source]);
                weights.Add(link.Weight);
            }
            biases.Add(node.Bias);
            compiled.Add(node.Id, nodes.Count - 1);
        }
        _nodes = nodes.ToArray(); _sources = sources.ToArray();
        _parameters = weights.Concat(biases).ToArray();
        _values = new float[_nodes.Length]; _raw = new float[_nodes.Length]; _extrema = new int[_nodes.Length];
        _adjoint = new double[_nodes.Length]; _gradient = new double[_parameters.Length];
        _first = new double[_parameters.Length]; _second = new double[_parameters.Length];
        if (optimizer is not null)
        {
            if (optimizer.Step < 0 || optimizer.First.Length != _parameters.Length || optimizer.Second.Length != _parameters.Length ||
                optimizer.First.Any(x => !double.IsFinite(x)) || optimizer.Second.Any(x => !double.IsFinite(x) || x < 0))
                throw new InvalidDataException("Invalid optimizer checkpoint.");
            _step = optimizer.Step;
            optimizer.First.CopyTo(_first, 0); optimizer.Second.CopyTo(_second, 0);
        }
    }

    public int InputCount => _original.InputCount;
    public int ActiveNeurons => _nodes.Length;
    public int ActiveLinks => _sources.Length;

    private float Source(ReadOnlySpan<float> input, int source) => source < InputCount ? input[source] : _values[source - InputCount];

    public void Predict(ReadOnlySpan<float> input, Span<float> logits)
    {
        if (input.Length != InputCount || logits.Length != Genome.Classes)
            throw new ArgumentException("Invalid classifier input/output size.");
        Forward(input);
        _values.AsSpan(_nodes.Length - Genome.Classes).CopyTo(logits);
    }

    private void Forward(ReadOnlySpan<float> input)
    {
        for (int i = 0; i < _nodes.Length; i++)
        {
            Node n = _nodes[i];
            float bias = _parameters[ActiveLinks + i];
            float combined = n.Aggregation switch
            {
                Aggregation.Sum => bias,
                Aggregation.Max => float.NegativeInfinity,
                Aggregation.Min => float.PositiveInfinity,
                _ => 0
            };
            int extremum = n.Offset;
            for (int j = n.Offset; j < n.Offset + n.Length; j++)
            {
                float weighted = Source(input, _sources[j]) * _parameters[j];
                if (n.Aggregation == Aggregation.Max)
                {
                    if (weighted > combined) { combined = weighted; extremum = j; }
                }
                else if (n.Aggregation == Aggregation.Min)
                {
                    if (weighted < combined) { combined = weighted; extremum = j; }
                }
                else combined += weighted;
            }
            if (n.Aggregation == Aggregation.Mean) combined /= n.Length;
            if (n.Aggregation != Aggregation.Sum) combined += bias;
            _extrema[i] = extremum;
            _raw[i] = combined;
            float z = Math.Clamp(combined, -32f, 32f);
            _values[i] = n.Activation switch
            {
                Activation.Tanh => MathF.Tanh(z),
                Activation.Relu => Math.Max(0, z),
                Activation.LeakyRelu => z < 0 ? 0.1f * z : z,
                Activation.Softsign => z / (1 + Math.Abs(z)),
                Activation.Sigmoid => 1 / (1 + MathF.Exp(-z)),
                _ => z
            };
        }
    }

    private double Derivative(int i)
    {
        float z = _raw[i], y = _values[i];
        if (z <= -32 || z >= 32) return 0; // Clamp is constant outside its non-saturated interval.
        return _nodes[i].Activation switch
        {
            Activation.Tanh => 1 - (double)y * y,
            Activation.Relu => z > 0 ? 1 : 0,
            Activation.LeakyRelu => z < 0 ? 0.1 : 1,
            Activation.Softsign => 1 / Math.Pow(1 + Math.Abs((double)z), 2),
            Activation.Sigmoid => (double)y * (1 - y),
            _ => 1
        };
    }

    /// <summary>Add one sample's exact cross-entropy gradient (a deterministic subgradient for max/min ties).</summary>
    public double Accumulate(ReadOnlySpan<float> input, int label)
    {
        if (input.Length != InputCount || label < 0 || label >= Genome.Classes)
            throw new ArgumentException("Invalid training sample.");
        Forward(input);
        Array.Clear(_adjoint);
        int start = _nodes.Length - Genome.Classes;
        ReadOnlySpan<float> logits = _values.AsSpan(start);
        double max = logits[Scoring.Predict(logits)], sum = 0;
        for (int d = 0; d < Genome.Classes; d++)
        {
            double e = Math.Exp(logits[d] - max);
            _adjoint[start + d] = e; sum += e;
        }
        for (int d = 0; d < Genome.Classes; d++)
            _adjoint[start + d] = _adjoint[start + d] / sum - (d == label ? 1 : 0);

        for (int i = _nodes.Length - 1; i >= 0; i--)
        {
            double delta = _adjoint[i] * Derivative(i);
            if (delta == 0) continue;
            Node n = _nodes[i];
            _gradient[ActiveLinks + i] += delta;
            int first = n.Offset, end = n.Offset + n.Length;
            if (n.Aggregation is Aggregation.Min or Aggregation.Max)
            { first = _extrema[i]; end = first + 1; }
            if (n.Aggregation == Aggregation.Mean) delta /= n.Length;
            for (int j = first; j < end; j++)
            {
                int source = _sources[j];
                _gradient[j] += delta * Source(input, source);
                if (source >= InputCount) _adjoint[source - InputCount] += delta * _parameters[j];
            }
        }
        _samples++;
        return max - logits[label] + Math.Log(sum);
    }

    public double[] MeanGradient() => _samples == 0 ? throw new InvalidOperationException("No accumulated batch.")
        : _gradient.Select(x => x / _samples).ToArray();

    public void Apply(double learningRate)
    {
        if (_samples == 0 || !double.IsFinite(learningRate) || learningRate <= 0)
            throw new ArgumentException("Invalid optimizer step.");
        const double b1 = 0.9, b2 = 0.999;
        _step++;
        double correction1 = 1 - Math.Pow(b1, _step), correction2 = 1 - Math.Pow(b2, _step);
        for (int i = 0; i < _parameters.Length; i++)
        {
            double g = _gradient[i] / _samples;
            if (!double.IsFinite(g)) throw new ArithmeticException("Non-finite sparse DAG gradient.");
            _first[i] = b1 * _first[i] + (1 - b1) * g;
            _second[i] = b2 * _second[i] + (1 - b2) * g * g;
            double delta = learningRate * (_first[i] / correction1) / (Math.Sqrt(_second[i] / correction2) + 1e-8);
            _parameters[i] = (float)Math.Clamp(_parameters[i] - delta, -8, 8);
        }
        ClearGradient();
    }

    public void ClearGradient()
    {
        Array.Clear(_gradient); _samples = 0;
    }

    public AdamState Optimizer() => new(_step, (double[])_first.Clone(), (double[])_second.Clone());

    // Unreachable cells/links are not trained or dropped. Export preserves exact topology and IDs.
    public Genome Export()
    {
        var all = _original.Nodes.ToBuilder();
        for (int i = 0; i < _nodes.Length; i++)
        {
            Node n = _nodes[i];
            var original = all[n.OriginalIndex];
            var inputs = original.Inputs.ToBuilder();
            for (int j = 0; j < n.Length; j++)
                inputs[j] = inputs[j] with { Weight = _parameters[n.Offset + j] };
            all[n.OriginalIndex] = original with { Bias = _parameters[ActiveLinks + i], Inputs = inputs.ToImmutable() };
        }
        return _original with { Nodes = all.ToImmutable() };
    }
}

public static class HybridTopology
{
    public static Genome Randomize(Genome genome, ulong seed)
    {
        var random = RandomSource.For(seed, -21);
        var nodes = genome.Nodes.ToBuilder();
        for (int i = 0; i < nodes.Count; i++)
        {
            var n = nodes[i]; var links = n.Inputs.ToBuilder();
            float scale = MathF.Sqrt(6f / n.Inputs.Length);
            for (int j = 0; j < links.Count; j++) links[j] = links[j] with { Weight = random.Signed(scale) };
            nodes[i] = n with { Bias = 0, Inputs = links.ToImmutable() };
        }
        var result = genome with { Nodes = nodes.ToImmutable() }; result.Validate(); return result;
    }

    // Explicit separate search-space expansion: preserve all original edges and cells, append
    // extra ReLU cells with random raw-pixel inputs, wire every added neuron into the outputs.
    public static Genome Expand(Genome genome, int extraHidden, int fanIn, ulong seed)
    {
        if (extraHidden < 1 || extraHidden > 512 || fanIn < 1 || fanIn > genome.InputCount)
            throw new ArgumentException("Invalid graph expansion.");
        var random = RandomSource.For(seed, -22);
        var nodes = ImmutableArray.CreateBuilder<Neuron>(genome.Nodes.Length + extraHidden);
        nodes.AddRange(genome.Nodes.Take(genome.HiddenCount));
        var added = new int[extraHidden];
        for (int i = 0; i < extraHidden; i++)
        {
            var pixels = Enumerable.Range(0, genome.InputCount).ToArray();
            random.Shuffle(pixels.AsSpan());
            var links = ImmutableArray.CreateBuilder<Link>(fanIn);
            for (int j = 0; j < fanIn; j++) links.Add(new Link(pixels[j], random.Signed(MathF.Sqrt(6f / fanIn))));
            added[i] = checked(genome.NextId + i);
            nodes.Add(new Neuron(added[i], 0, Activation.Relu, links.MoveToImmutable()));
        }
        foreach (var output in genome.Nodes.Skip(genome.HiddenCount))
        {
            var links = output.Inputs.ToBuilder();
            foreach (int id in added) links.Add(new Link(id, random.Signed(1f / MathF.Sqrt(extraHidden))));
            nodes.Add(output with { Inputs = links.ToImmutable() });
        }
        var result = genome with { NextId = checked(genome.NextId + extraHidden), Nodes = nodes.MoveToImmutable() };
        result.Validate(); return result;
    }
}

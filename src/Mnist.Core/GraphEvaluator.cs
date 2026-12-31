using System.Buffers;
using System.Numerics;
using System.Runtime.InteropServices;

namespace Mnist.Core;

public interface IClassifier
{
    int InputCount { get; }
    int ActiveNeurons { get; }
    int ActiveLinks { get; }
    void Predict(ReadOnlySpan<float> input, Span<float> logits);
}

public sealed class GraphEvaluator : IClassifier
{
    private readonly record struct Step(Activation Activation, Aggregation Aggregation, float Bias, int Offset, int Length);
    private readonly record struct CompiledLink(int Source, float Weight);
    private readonly Step[] _steps;
    private readonly CompiledLink[] _links;
    private readonly int[] _outputs;
    private readonly float[] _values;

    public GraphEvaluator(Genome genome)
    {
        genome.Validate();
        InputCount = genome.InputCount;
        var index = genome.Nodes.Select((node, i) => (node.Id, Index: i)).ToDictionary(x => x.Id, x => x.Index);
        var useful = new bool[genome.Nodes.Length];
        // Reverse traversal in topological order: all dependencies of marked sinks.
        for (int i = genome.HiddenCount; i < useful.Length; i++) useful[i] = true;
        for (int i = useful.Length - 1; i >= 0; i--)
            if (useful[i])
                foreach (Link link in genome.Nodes[i].Inputs)
                    if (link.Source >= InputCount) useful[index[link.Source]] = true;
        _outputs = new int[Genome.Classes];
        _steps = new Step[useful.Count(x => x)];
        _values = new float[_steps.Length];
        var links = new List<CompiledLink>();
        var compiledIndex = new Dictionary<int, int>();
        int step = 0;
        for (int i = 0; i < useful.Length; i++)
        {
            if (!useful[i]) continue;
            var node = genome.Nodes[i];
            _steps[step] = new Step(node.Activation, node.Aggregation, node.Bias, links.Count, node.Inputs.Length);
            foreach (Link link in node.Inputs)
                links.Add(new CompiledLink(link.Source < InputCount ? link.Source : InputCount + compiledIndex[link.Source], link.Weight));
            compiledIndex.Add(node.Id, step);
            if (i >= genome.HiddenCount) _outputs[i - genome.HiddenCount] = step;
            step++;
        }
        _links = links.ToArray();
    }

    public int InputCount { get; }
    public int ActiveNeurons => _steps.Length;
    public int ActiveLinks => _links.Length;

    // Not thread safe; one evaluator per candidate/worker. No per-image allocation
    // and no state from previous inputs (each reachable step overwrites its value).
    public void Predict(ReadOnlySpan<float> input, Span<float> logits)
    {
        if (input.Length != InputCount || logits.Length != Genome.Classes)
            throw new ArgumentException("Invalid classifier input/output size.");
        for (int i = 0; i < _steps.Length; i++)
        {
            Step step = _steps[i];
            // Most evolved raw-pixel graphs contain only Sum nodes. Hoist
            // aggregation dispatch out of their inner link loop; preserve
            // multiplication/addition order and float precision exactly.
            float combined;
            if (step.Aggregation == Aggregation.Sum)
            {
                combined = step.Bias;
                int end = step.Offset + step.Length;
                for (int j = step.Offset; j < end; j++)
                {
                    var link = _links[j];
                    float value = link.Source < InputCount ? input[link.Source] : _values[link.Source - InputCount];
                    float weighted = value * link.Weight;
                    combined += weighted;
                }
            }
            else
            {
                combined = step.Aggregation switch
                {
                    Aggregation.Max => float.NegativeInfinity,
                    Aggregation.Min => float.PositiveInfinity,
                    Aggregation.Product => 1,
                    _ => 0
                };
                int end = step.Offset + step.Length;
                for (int j = step.Offset; j < end; j++)
                {
                    var link = _links[j];
                    float value = link.Source < InputCount ? input[link.Source] : _values[link.Source - InputCount];
                    float weighted = value * link.Weight;
                    combined = step.Aggregation switch
                    {
                        Aggregation.Max => Math.Max(combined, weighted),
                        Aggregation.Min => Math.Min(combined, weighted),
                        Aggregation.AbsDifference => j == step.Offset
                            ? weighted : combined - weighted / (step.Length - 1),
                        Aggregation.Product => Math.Clamp(combined * weighted, -32f, 32f),
                        _ => combined + weighted
                    };
                }
                if (step.Aggregation == Aggregation.Mean) combined /= step.Length;
                if (step.Aggregation == Aggregation.AbsDifference && step.Length > 1) combined = Math.Abs(combined);
                combined += step.Bias;
            }
            // Prevent overflow for arbitrarily deep graphs.
            float z = Math.Clamp(combined, -32f, 32f);
            _values[i] = Activate(step.Activation, z);
        }
        for (int digit = 0; digit < Genome.Classes; digit++) logits[digit] = _values[_outputs[digit]];
    }
    // SIMD across independent images (not neurons). Each lane traverses the
    // identical arbitrary DAG and preserves the scalar link accumulation order.
    // Unsupported aggregation types retain the reference scalar evaluator.
    internal Fitness EvaluatePacked(PackedSamples batch, CancellationToken token)
    {
        if (!Vector.IsHardwareAccelerated || _steps.Any(s => s.Aggregation != Aggregation.Sum))
            return Scoring.Evaluate(this, batch.Original, token);
        if (batch.InputCount != InputCount) throw new ArgumentException("Invalid packed input size.");
        var values = new Vector<float>[_steps.Length];
        var weights = new Vector<float>[_links.Length];
        for (int i = 0; i < weights.Length; i++) weights[i] = new Vector<float>(_links[i].Weight);
        Span<float> temp = stackalloc float[Vector<float>.Count];
        Span<float> logits = stackalloc float[Genome.Classes];
        var low = new Vector<float>(-32);
        var high = new Vector<float>(32);
        double loss = 0;
        int correct = 0;
        int width = Vector<float>.Count;
        for (int block = 0; block < batch.Blocks; block++)
        {
            token.ThrowIfCancellationRequested();
            int offset = block * InputCount;
            for (int i = 0; i < _steps.Length; i++)
            {
                var step = _steps[i];
                Vector<float> sum = new(step.Bias);
                int end = step.Offset + step.Length;
                for (int j = step.Offset; j < end; j++)
                {
                    int source = _links[j].Source;
                    var vector = source < InputCount ? batch.Inputs[offset + source] : values[source - InputCount];
                    var weighted = vector * weights[j];
                    sum += weighted;
                }
                if (step.Activation == Activation.Linear)
                    values[i] = Vector.Min(high, Vector.Max(low, sum));
                else
                {
                    sum.CopyTo(temp);
                    for (int lane = 0; lane < width; lane++)
                    {
                        float z = Math.Clamp(temp[lane], -32f, 32f);
                        temp[lane] = Activate(step.Activation, z);
                    }
                    values[i] = new Vector<float>(temp);
                }
            }
            // Same original sample order for the floating-point loss reduction.
            for (int lane = 0; lane < width && block * width + lane < batch.Original.Length; lane++)
            {
                int sample = block * width + lane;
                for (int digit = 0; digit < Genome.Classes; digit++)
                    logits[digit] = values[_outputs[digit]][lane];
                byte label = batch.Original[sample].Label;
                if (Scoring.Predict(logits) == label) correct++;
                loss += Scoring.CrossEntropy(logits, label);
            }
        }
        return new Fitness(loss / batch.Original.Length, (double)correct / batch.Original.Length, ActiveNeurons, ActiveLinks);
    }

    private static float Activate(Activation activation, float z) => activation switch
    {
        Activation.Tanh => MathF.Tanh(z),
        Activation.Relu => Math.Max(0, z),
        Activation.LeakyRelu => z < 0 ? 0.1f * z : z,
        Activation.Softsign => z / (1 + Math.Abs(z)),
        Activation.Sigmoid => 1 / (1 + MathF.Exp(-z)),
        _ => z
    };
}

// A single immutable transpose per generation, shared by all candidates.
// The original samples are retained for labels, tail length and scalar fallback.
internal sealed class PackedSamples : IDisposable
{
    public Vector<float>[] Inputs { get; }
    public Sample[] Original { get; }
    public int Blocks { get; }
    public int InputCount { get; }

    public PackedSamples(Sample[] samples, CancellationToken token)
    {
        if (samples.Length == 0) throw new ArgumentException("No samples.");
        Original = samples;
        InputCount = samples[0].Pixels.Length;
        int width = Vector<float>.Count;
        Blocks = (samples.Length + width - 1) / width;
        int length = checked(Blocks * InputCount);
        Inputs = ArrayPool<Vector<float>>.Shared.Rent(length);
        try
        {
            // Only the unused lanes of the final block need initialization.
            if (samples.Length % width != 0)
                Inputs.AsSpan((Blocks - 1) * InputCount, InputCount).Clear();
            Span<float> lanes = MemoryMarshal.Cast<Vector<float>, float>(Inputs.AsSpan(0, length));
            for (int i = 0; i < samples.Length; i++)
            {
                if ((i & 63) == 0) token.ThrowIfCancellationRequested();
                int block = i / width, lane = i % width;
                ReadOnlySpan<float> input = samples[i].Pixels.Span;
                if (input.Length != InputCount) throw new ArgumentException("Mismatched sample dimensions.");
                for (int p = 0; p < input.Length; p++)
                    lanes[(block * InputCount + p) * width + lane] = input[p];
            }
        }
        catch
        {
            ArrayPool<Vector<float>>.Shared.Return(Inputs);
            throw;
        }
    }

    public void Dispose() => ArrayPool<Vector<float>>.Shared.Return(Inputs);
}

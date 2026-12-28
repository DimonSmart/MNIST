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
    private readonly record struct Step(Activation Activation, float Bias, int Offset, int Length);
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
            _steps[step] = new Step(node.Activation, node.Bias, links.Count, node.Inputs.Length);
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
            float sum = step.Bias;
            int end = step.Offset + step.Length;
            for (int j = step.Offset; j < end; j++)
            {
                var link = _links[j];
                float value = link.Source < InputCount ? input[link.Source] : _values[link.Source - InputCount];
                sum += value * link.Weight;
            }
            // Prevent overflow for arbitrarily deep graphs. Same semantics for all evaluations.
            sum = Math.Clamp(sum, -32f, 32f);
            _values[i] = step.Activation switch
            {
                Activation.Tanh => MathF.Tanh(sum),
                Activation.Relu => Math.Max(0, sum),
                _ => sum
            };
        }
        for (int digit = 0; digit < Genome.Classes; digit++) logits[digit] = _values[_outputs[digit]];
    }
}

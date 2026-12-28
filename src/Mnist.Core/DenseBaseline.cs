using System.Collections.Immutable;
using System.Diagnostics;

namespace Mnist.Core;

public sealed record DenseModel(int InputCount, int Hidden, ImmutableArray<float> InputWeights,
    ImmutableArray<float> InputBias, ImmutableArray<float> OutputWeights, ImmutableArray<float> OutputBias);

public sealed class DenseEvaluator : IClassifier
{
    private readonly DenseModel _model;
    private readonly float[] _hidden;
    public DenseEvaluator(DenseModel model)
    {
        _model = model;
        int connected = model.Hidden == 0 ? model.InputCount : model.Hidden;
        if (model.InputCount <= 0 || model.Hidden < 0 ||
            model.InputWeights.Length != model.InputCount * model.Hidden ||
            model.InputBias.Length != model.Hidden ||
            model.OutputWeights.Length != Genome.Classes * connected || model.OutputBias.Length != Genome.Classes)
            throw new InvalidDataException("Malformed dense model.");
        _hidden = new float[model.Hidden];
    }

    public int InputCount => _model.InputCount;
    public int ActiveNeurons => _model.Hidden + Genome.Classes;
    public int ActiveLinks => _model.InputWeights.Length + _model.OutputWeights.Length;
    public void Predict(ReadOnlySpan<float> input, Span<float> logits)
    {
        if (input.Length != InputCount || logits.Length != Genome.Classes)
            throw new ArgumentException("Invalid input/output size.");
        ForwardHidden(input, _model.InputWeights.AsSpan(), _model.InputBias.AsSpan(), _hidden);
        ReadOnlySpan<float> features = _hidden.Length == 0 ? input : _hidden;
        ForwardOutput(features, _model.OutputWeights.AsSpan(), _model.OutputBias.AsSpan(), logits);
    }

    internal static void ForwardHidden(ReadOnlySpan<float> input, ReadOnlySpan<float> weights,
        ReadOnlySpan<float> bias, Span<float> hidden)
    {
        for (int h = 0; h < hidden.Length; h++)
        {
            float sum = bias[h];
            int offset = h * input.Length;
            for (int i = 0; i < input.Length; i++) sum += weights[offset + i] * input[i];
            hidden[h] = Math.Max(0, sum);
        }
    }

    internal static void ForwardOutput(ReadOnlySpan<float> features, ReadOnlySpan<float> weights,
        ReadOnlySpan<float> bias, Span<float> logits)
    {
        for (int digit = 0; digit < Genome.Classes; digit++)
        {
            float sum = bias[digit];
            int offset = digit * features.Length;
            for (int i = 0; i < features.Length; i++) sum += weights[offset + i] * features[i];
            logits[digit] = sum;
        }
    }
}

public sealed record BaselineResult(DenseModel Model, Metrics Validation, double TrainingSeconds, int CompletedEpochs, int SelectedEpoch);

public static class DenseTraining
{
    // Standard one-hidden-layer ReLU classifier, or softmax logistic regression
    // when hidden == 0. No external framework or GPU needed for this baseline.
    public static BaselineResult Train(DataSplit data, int hidden, int epochs, ulong seed,
        CancellationToken token = default, Action<int, Metrics>? progress = null)
    {
        if (hidden < 0 || hidden > 1024 || epochs < 1) throw new ArgumentException("Invalid baseline settings.");
        int inputs = data.Train[0].Pixels.Length, outputInputs = hidden == 0 ? inputs : hidden;
        var random = RandomSource.For(seed, -2);
        var iw = new float[inputs * hidden]; var ib = new float[hidden];
        var ow = new float[outputInputs * Genome.Classes]; var ob = new float[Genome.Classes];
        for (int i = 0; i < iw.Length; i++) iw[i] = random.Signed(MathF.Sqrt(6f / inputs));
        for (int i = 0; i < ow.Length; i++) ow[i] = random.Signed(MathF.Sqrt(6f / outputInputs));
        int[] order = Enumerable.Range(0, data.Train.Length).ToArray();
        var hiddenValues = new float[hidden];
        var hiddenDelta = new float[hidden];
        Span<float> logits = stackalloc float[Genome.Classes];
        Span<float> probabilities = stackalloc float[Genome.Classes];
        DenseModel Snapshot() => new(inputs, hidden, ImmutableArray.CreateRange(iw), ImmutableArray.CreateRange(ib),
            ImmutableArray.CreateRange(ow), ImmutableArray.CreateRange(ob));
        var timer = Stopwatch.StartNew();
        DenseModel? selected = null; Metrics? selectedMetrics = null; int selectedEpoch = 0;
        for (int epoch = 0; epoch < epochs; epoch++)
        {
            random.Shuffle(order.AsSpan());
            float rate = 0.05f / MathF.Sqrt(1 + epoch * 0.2f);
            for (int k = 0; k < order.Length; k++)
            {
                if ((k & 63) == 0) token.ThrowIfCancellationRequested();
                Sample sample = data.Train[order[k]];
                ReadOnlySpan<float> input = sample.Pixels.Span;
                DenseEvaluator.ForwardHidden(input, iw, ib, hiddenValues);
                ReadOnlySpan<float> features = hidden == 0 ? input : hiddenValues;
                DenseEvaluator.ForwardOutput(features, ow, ob, logits);
                float max = logits[Scoring.Predict(logits)], sum = 0;
                for (int j = 0; j < logits.Length; j++) sum += probabilities[j] = MathF.Exp(logits[j] - max);
                for (int j = 0; j < logits.Length; j++) probabilities[j] = probabilities[j] / sum - (j == sample.Label ? 1 : 0);
                if (hidden > 0)
                {
                    for (int h = 0; h < hidden; h++)
                    {
                        float delta = 0;
                        if (hiddenValues[h] > 0)
                            for (int j = 0; j < Genome.Classes; j++) delta += probabilities[j] * ow[j * hidden + h];
                        hiddenDelta[h] = delta;
                    }
                    for (int h = 0; h < hidden; h++)
                    {
                        float delta = rate * hiddenDelta[h];
                        ib[h] -= delta;
                        int off = h * inputs;
                        for (int i = 0; i < inputs; i++) iw[off + i] -= delta * input[i];
                    }
                }
                for (int j = 0; j < Genome.Classes; j++)
                {
                    float delta = rate * probabilities[j];
                    ob[j] -= delta;
                    int off = j * outputInputs;
                    for (int i = 0; i < outputInputs; i++) ow[off + i] -= delta * features[i];
                }
            }
            DenseModel model = Snapshot();
            Metrics metrics = Scoring.Measure(new DenseEvaluator(model), data.Validation, token);
            progress?.Invoke(epoch + 1, metrics);
            if (selectedMetrics == null || metrics.Loss < selectedMetrics.Loss)
            {
                selected = model;
                selectedMetrics = metrics;
                selectedEpoch = epoch + 1;
            }
        }
        return new BaselineResult(selected!, selectedMetrics!, timer.Elapsed.TotalSeconds, epochs, selectedEpoch);
    }
}

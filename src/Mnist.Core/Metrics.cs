using System.Collections.Immutable;
using System.Diagnostics;

namespace Mnist.Core;

public sealed record ClassMetrics(int Digit, int Support, int TruePositive, int FalsePositive, int FalseNegative,
    double Precision, double Recall, double F1);
public sealed record Metrics(int Samples, int Correct, double Loss, double Accuracy, double MacroPrecision,
    double MacroRecall, double MacroF1, ImmutableArray<ClassMetrics> PerClass)
{
    public static Metrics FromConfusion(int[] matrix, double loss)
    {
        if (matrix.Length != Genome.Classes * Genome.Classes || matrix.Any(x => x < 0))
            throw new ArgumentException("Expected 10×10 non-negative confusion matrix.");
        var perClass = ImmutableArray.CreateBuilder<ClassMetrics>(Genome.Classes);
        int n = matrix.Sum(), correct = 0;
        if (n <= 0 || !double.IsFinite(loss) || loss < 0) throw new ArgumentException("Invalid metrics data.");
        for (int c = 0; c < Genome.Classes; c++)
        {
            int tp = matrix[c * Genome.Classes + c], actual = 0, predicted = 0;
            correct += tp;
            for (int i = 0; i < Genome.Classes; i++)
            {
                actual += matrix[c * Genome.Classes + i];
                predicted += matrix[i * Genome.Classes + c];
            }
            double p = predicted == 0 ? 0 : (double)tp / predicted;
            double r = actual == 0 ? 0 : (double)tp / actual;
            double f = p + r == 0 ? 0 : 2 * p * r / (p + r);
            perClass.Add(new ClassMetrics(c, actual, tp, predicted - tp, actual - tp, p, r, f));
        }
        var result = perClass.MoveToImmutable();
        return new Metrics(n, correct, loss, (double)correct / n,
            result.Average(x => x.Precision), result.Average(x => x.Recall), result.Average(x => x.F1), result);
    }
}

public readonly record struct Fitness(double Loss, double Accuracy, int ActiveNeurons, int ActiveLinks)
{
    public double Objective(double linkPenalty, double accuracyWeight = 0) =>
        Loss + linkPenalty * ActiveLinks + accuracyWeight * (1 - Accuracy);
}

public static class Scoring
{
    // One deterministic prediction and stable log-sum-exp loss.
    public static int Predict(ReadOnlySpan<float> logits)
    {
        int best = 0;
        for (int i = 1; i < logits.Length; i++)
            if (logits[i] > logits[best]) best = i;
        return best;
    }

    public static double CrossEntropy(ReadOnlySpan<float> logits, int label)
    {
        int best = Predict(logits);
        double max = logits[best], sum = 0;
        for (int i = 0; i < logits.Length; i++) sum += Math.Exp(logits[i] - max);
        return max - logits[label] + Math.Log(sum);
    }

    public static Fitness Evaluate(IClassifier model, ReadOnlySpan<Sample> samples, CancellationToken token = default)
    {
        if (samples.IsEmpty) throw new ArgumentException("No samples.");
        Span<float> logits = stackalloc float[Genome.Classes];
        double loss = 0;
        int correct = 0;
        for (int i = 0; i < samples.Length; i++)
        {
            if ((i & 63) == 0) token.ThrowIfCancellationRequested();
            Sample sample = samples[i];
            model.Predict(sample.Pixels.Span, logits);
            if (Predict(logits) == sample.Label) correct++;
            loss += CrossEntropy(logits, sample.Label);
        }
        return new Fitness(loss / samples.Length, (double)correct / samples.Length, model.ActiveNeurons, model.ActiveLinks);
    }

    public static Metrics Measure(IClassifier model, ReadOnlySpan<Sample> samples, CancellationToken token = default)
    {
        if (samples.IsEmpty) throw new ArgumentException("No samples.");
        Span<float> logits = stackalloc float[Genome.Classes];
        int[] matrix = new int[Genome.Classes * Genome.Classes];
        double loss = 0;
        for (int i = 0; i < samples.Length; i++)
        {
            if ((i & 63) == 0) token.ThrowIfCancellationRequested();
            Sample sample = samples[i];
            model.Predict(sample.Pixels.Span, logits);
            matrix[sample.Label * Genome.Classes + Predict(logits)]++;
            loss += CrossEntropy(logits, sample.Label);
        }
        return Metrics.FromConfusion(matrix, loss / samples.Length);
    }

    public static double InferenceMilliseconds(IClassifier model, ReadOnlySpan<Sample> samples, int repeats = 3)
    {
        if (samples.IsEmpty || repeats < 1) throw new ArgumentException("No benchmark samples.");
        Span<float> logits = stackalloc float[Genome.Classes];
        foreach (Sample sample in samples[..Math.Min(samples.Length, 64)]) model.Predict(sample.Pixels.Span, logits);
        var timer = Stopwatch.StartNew();
        float checksum = 0;
        for (int j = 0; j < repeats; j++)
            foreach (Sample sample in samples)
            {
                model.Predict(sample.Pixels.Span, logits);
                checksum += logits[Predict(logits)];
            }
        timer.Stop();
        GC.KeepAlive(checksum);
        return timer.Elapsed.TotalMilliseconds / (samples.Length * repeats);
    }
}

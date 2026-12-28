using System.IO.Compression;
using System.Runtime.InteropServices;
using System.Reflection;
using System.Text;
using Mnist.Core;

namespace Mnist.Cli;

internal sealed record ModelResult(string Name, Metrics Validation, Metrics? Test,
    int ActiveNeurons, int ActiveLinks, double? InferenceMsPerImage, double TrainingSeconds);
internal sealed record ExternalReference(string Name, double Accuracy, string Dataset, string Source, string Note);
internal sealed record RunSummary(string Status, int CompletedGenerations, ExperimentConfig Config, string Runtime,
    string Os, string BuildVersion, int LogicalProcessors, int Workers, string TrainFingerprint, string? TestFingerprint,
    ModelResult? EvolvedGraph, ModelResult? DenseBaseline, ExternalReference Reference);

internal static class Results
{
    // Published author report, NOT a personally verified leaderboard rank.
    public static readonly ExternalReference Reference = new("Kaggle CNN example", .995,
        "Kaggle Digit Recognizer 28,000-image competition test set",
        "https://www.kaggle.com/competitions/digit-recognizer/discussion/523227",
        "Notebook author's reported public accuracy; precision/recall/F1 unavailable. Different split, not directly comparable.");

    public static string MetricsLine(Metrics m) =>
        FormattableString.Invariant($"acc={m.Accuracy:P2} P={m.MacroPrecision:P2} R={m.MacroRecall:P2} F1={m.MacroF1:P2}");

    public static void Save(string directory, Checkpoint state, int workers, string status = "running",
        Sample[]? test = null, string? testFingerprint = null, CancellationToken token = default)
    {
        CheckpointStore.Save(Path.Combine(directory, "checkpoint.json"), state);
        if (state.Champion != null)
            CheckpointStore.WriteJson(Path.Combine(directory, "best.json"), state.Champion);
        if (state.Baseline != null)
            CheckpointStore.WriteJson(Path.Combine(directory, "baseline.json"), state.Baseline);
        var csv = new StringBuilder("generation,train_batch_loss,train_accuracy,train_objective,validation_accuracy,validation_macro_precision,validation_macro_recall,validation_macro_f1,validation_loss,champion_generation,active_neurons,active_links,allocated_neurons,allocated_links,seconds,baseline_validation_accuracy,baseline_validation_macro_precision,baseline_validation_macro_recall,baseline_validation_macro_f1,external_reference_accuracy\n");
        foreach (GenerationReport g in state.Progress)
        {
            Metrics m = g.ChampionValidation;
            csv.Append(FormattableString.Invariant($"{g.Generation},{g.BestTraining.Loss:R},{g.BestTraining.Accuracy:R},{g.TrainingObjective:R},{m.Accuracy:R},{m.MacroPrecision:R},{m.MacroRecall:R},{m.MacroF1:R},{m.Loss:R},{g.ChampionGeneration},{g.ActiveNeurons},{g.ActiveLinks},{g.AllocatedNeurons},{g.AllocatedLinks},{g.Seconds:R}"));
            Metrics? b = state.Baseline?.Validation;
            csv.Append(b == null ? ",,,," : FormattableString.Invariant($",{b.Accuracy:R},{b.MacroPrecision:R},{b.MacroRecall:R},{b.MacroF1:R}"));
            csv.Append(FormattableString.Invariant($",{Reference.Accuracy:R}"));
            csv.Append('\n');
        }
        CheckpointStore.WriteText(Path.Combine(directory, "progress.csv"), csv.ToString());
        ModelResult? graphResult = null, baselineResult = null;
        if (state.Champion is Champion champion)
        {
            var graph = new GraphEvaluator(champion.Genome);
            graphResult = new ModelResult("evolved sparse DAG", champion.Validation,
                test == null ? null : Scoring.Measure(graph, test, token), graph.ActiveNeurons, graph.ActiveLinks,
                test == null ? null : Scoring.InferenceMilliseconds(graph, test), state.EvolutionSeconds);
        }
        if (state.Baseline is BaselineResult baseline)
        {
            var model = new DenseEvaluator(baseline.Model);
            baselineResult = new ModelResult(baseline.Model.Hidden == 0 ? "dense softmax baseline" : "dense MLP baseline", baseline.Validation,
                test == null ? null : Scoring.Measure(model, test, token), model.ActiveNeurons, model.ActiveLinks,
                test == null ? null : Scoring.InferenceMilliseconds(model, test), baseline.TrainingSeconds);
        }
        var summary = new RunSummary(status, state.NextGeneration, state.Config, RuntimeInformation.FrameworkDescription,
            RuntimeInformation.OSDescription, typeof(Checkpoint).Assembly.GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion ?? "unknown", Environment.ProcessorCount, workers, state.TrainFingerprint, testFingerprint,
            graphResult, baselineResult, Reference);
        CheckpointStore.WriteJson(Path.Combine(directory, "summary.json"), summary);
        Bundle(directory);
        if (status != "running")
        {
            Console.WriteLine($"Status: {status}; completed generations {state.NextGeneration}.");
            foreach (ModelResult model in new[] { graphResult, baselineResult }.OfType<ModelResult>())
            {
                Console.WriteLine($"{model.Name}: validation {MetricsLine(model.Validation)}; nodes={model.ActiveNeurons} links={model.ActiveLinks} train={model.TrainingSeconds:F2}s");
                if (model.Test is Metrics metrics)
                {
                    Console.WriteLine($"  official test {MetricsLine(metrics)}; inference={model.InferenceMsPerImage:F6} ms/image; n={metrics.Samples}");
                    foreach (ClassMetrics c in metrics.PerClass)
                        Console.WriteLine($"  digit {c.Digit} n={c.Support} P={c.Precision:P2} R={c.Recall:P2} F1={c.F1:P2}");
                }
            }
        }
    }

    public static void Bundle(string directory)
    {
        string final = Path.Combine(directory, "result.zip");
        string temp = final + "." + Guid.NewGuid().ToString("N") + ".tmp";
        try
        {
            using (var stream = File.Create(temp))
            using (var zip = new ZipArchive(stream, ZipArchiveMode.Create))
                foreach (string file in new[] { "checkpoint.json", "best.json", "baseline.json", "progress.csv", "summary.json" })
                {
                    string path = Path.Combine(directory, file);
                    if (File.Exists(path)) zip.CreateEntryFromFile(path, file, CompressionLevel.Fastest);
                }
            File.Move(temp, final, overwrite: true);
        }
        finally { File.Delete(temp); }
    }
}

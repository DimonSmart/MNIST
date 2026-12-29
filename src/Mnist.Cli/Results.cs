using System.IO.Compression;
using System.Runtime.InteropServices;
using System.Reflection;
using System.Text;
using System.Text.Json;
using Mnist.Core;

namespace Mnist.Cli;

internal sealed record ModelResult(string Name, Metrics Validation, Metrics? Test,
    int ActiveNeurons, int ActiveLinks, double? InferenceMsPerImage, double TrainingSeconds);
internal sealed record ExternalReference(string Name, double Accuracy, string Dataset, string Source, string Note);
internal sealed record RunSummary(string Status, int CompletedGenerations, ExperimentConfig Config, string Runtime,
    string Os, string BuildVersion, int LogicalProcessors, int Workers, int ReportEvery, double RunWallSeconds, string TrainFingerprint, string? TestFingerprint,
    ModelResult? EvolvedGraph, ModelResult? DenseBaseline, ExternalReference Reference,
    double? InputPipelineMsPerImage = null);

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
        Sample[]? test = null, string? testFingerprint = null, CancellationToken token = default, double? inputPipelineMs = null, bool visualize = false)
    {
        CheckpointStore.Save(Path.Combine(directory, "checkpoint.json"), state);
        if (state.Baseline != null)
            CheckpointStore.WriteJson(Path.Combine(directory, "baseline.json"), state.Baseline);
        var csv = new StringBuilder("generation,train_batch_loss,train_accuracy,train_objective,validation_accuracy,validation_macro_precision,validation_macro_recall,validation_macro_f1,validation_loss,champion_generation,active_neurons,active_links,allocated_neurons,allocated_links,seconds,baseline_validation_accuracy,baseline_validation_macro_precision,baseline_validation_macro_recall,baseline_validation_macro_f1,external_reference_accuracy,pop_hidden_min,pop_hidden_mean,pop_hidden_max,pop_links_min,pop_links_mean,pop_links_max,pop_active_neurons_min,pop_active_neurons_mean,pop_active_neurons_max,pop_active_links_min,pop_active_links_mean,pop_active_links_max,mutated_children,hidden_grew,hidden_shrank,links_grew,links_shrank,evolution_elapsed_seconds,run_wall_elapsed_seconds,pop_fanin_min,pop_fanin_mean,pop_fanin_max\n");
        IEnumerable<GenerationReport> reports = state.Progress;
        if (state.Latest is GenerationReport latest &&
            (state.Progress.IsEmpty || state.Progress[^1].Generation != latest.Generation))
            reports = reports.Append(latest);
        double cumulativeEvolution = 0;
        foreach (GenerationReport g in reports)
        {
            Metrics m = g.ChampionValidation;
            csv.Append(FormattableString.Invariant($"{g.Generation},{g.BestTraining.Loss:R},{g.BestTraining.Accuracy:R},{g.TrainingObjective:R},{m.Accuracy:R},{m.MacroPrecision:R},{m.MacroRecall:R},{m.MacroF1:R},{m.Loss:R},{g.ChampionGeneration},{g.ActiveNeurons},{g.ActiveLinks},{g.AllocatedNeurons},{g.AllocatedLinks},{g.Seconds:R}"));
            Metrics? b = state.Baseline?.Validation;
            csv.Append(b == null ? ",,,," : FormattableString.Invariant($",{b.Accuracy:R},{b.MacroPrecision:R},{b.MacroRecall:R},{b.MacroF1:R}"));
            csv.Append(FormattableString.Invariant($",{Reference.Accuracy:R}"));
            if (g.Structure is StructureStats structure)
            {
                foreach (SizeRange range in new[] { structure.Hidden, structure.AllocatedLinks, structure.ActiveNeurons, structure.ActiveLinks })
                    csv.Append(FormattableString.Invariant($",{range.Min},{range.Mean:R},{range.Max}"));
                MutationCounts mCount = structure.Mutations;
                csv.Append(FormattableString.Invariant($",{mCount.MutatedChildren},{mCount.HiddenGrew},{mCount.HiddenShrank},{mCount.LinksGrew},{mCount.LinksShrank}"));
            }
            else csv.Append(',', 17); // old checkpoint rows did not record population telemetry
            cumulativeEvolution = g.CumulativeEvolutionSeconds ?? cumulativeEvolution + g.Seconds;
            csv.Append(FormattableString.Invariant($",{cumulativeEvolution:R},"));
            if (g.WallSeconds is double wall) csv.Append(wall.ToString("R", System.Globalization.CultureInfo.InvariantCulture));
            if (g.Structure?.FanIn is SizeRange fanIn)
                csv.Append(FormattableString.Invariant($",{fanIn.Min},{fanIn.Mean:R},{fanIn.Max}"));
            else csv.Append(",,,");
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
            RuntimeInformation.OSDescription, typeof(Checkpoint).Assembly.GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion ?? "unknown", Environment.ProcessorCount, workers, state.ReportEvery, state.RunWallSeconds, state.TrainFingerprint, testFingerprint,
            graphResult, baselineResult, Reference, inputPipelineMs);
        CheckpointStore.WriteJson(Path.Combine(directory, "summary.json"), summary);
        Bundle(directory, state, visualize);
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

    public static InputFeatureMode? ReadFeatures(string directory)
    {
        string path = Path.Combine(directory, "summary.json");
        if (!File.Exists(path)) return null;
        using var stream = File.OpenRead(path);
        using var document = JsonDocument.Parse(stream);
        if (document.RootElement.TryGetProperty("config", out var config) &&
            config.TryGetProperty("features", out var features))
            return features.Deserialize<InputFeatureMode>(CheckpointStore.Json);
        return InputFeatureMode.Raw;
    }

    // Package the champion of this exact checkpoint, rather than a live best
    // file which may be ahead of or briefly behind the resumable state.
    public static void Bundle(string directory, Checkpoint state, bool visualize)
    {
        string final = Path.Combine(directory, "result.zip");
        string temp = final + "." + Guid.NewGuid().ToString("N") + ".tmp";
        try
        {
            using (var stream = File.Create(temp))
            using (var zip = new ZipArchive(stream, ZipArchiveMode.Create))
            {
                foreach (string file in new[] { "checkpoint.json", "baseline.json", "progress.csv", "summary.json" })
                {
                    string path = Path.Combine(directory, file);
                    if (File.Exists(path)) zip.CreateEntryFromFile(path, file, CompressionLevel.Fastest);
                }
                if (state.Champion is Champion champion)
                {
                    using (var entry = zip.CreateEntry("best.json", CompressionLevel.Fastest).Open())
                        JsonSerializer.Serialize(entry, champion, CheckpointStore.Json);
                    if (visualize)
                    {
                        using var writer = new StreamWriter(zip.CreateEntry("best-network.svg", CompressionLevel.Fastest).Open());
                        writer.Write(NetworkGraph.RenderSvg(champion, state.Config.Features));
                    }
                }
            }
            File.Move(temp, final, overwrite: true);
        }
        finally { File.Delete(temp); }
    }
}

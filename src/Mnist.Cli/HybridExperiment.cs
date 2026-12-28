using System.Collections.Immutable;
using System.Diagnostics;
using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using Mnist.Core;

namespace Mnist.Cli;

internal static class HybridExperiment
{
    private sealed record Settings(string SourceSha256, ulong Seed, int Resolution, int TrainCount, int ValidationCount,
        string Mode, int ExtraHidden, int ExtraFanIn, int BatchSize, double LearningRate, int Shift,
        string? PruneSourceSha256 = null, double? PruneFraction = null, string? PruneMethod = null, int? PruneTargetLinks = null);
    private sealed record EpochResult(int Epoch, double TrainLoss, Metrics Validation, double Seconds);
    private sealed record State(Settings Config, int Epoch, Genome Current, AdamState Optimizer, Genome Best,
        int BestEpoch, Metrics BestValidation, Metrics SourceValidation, Metrics StartingValidation,
        double TrainingSeconds, ImmutableArray<EpochResult> Progress,
        Metrics? PruneSourceValidation = null, int? PruneSourceNodes = null, int? PruneSourceLinks = null);

    private sealed record Summary(string Status, Settings Config, int CompletedEpochs, int BestEpoch,
        Metrics SourceValidation, Metrics StartingValidation, Metrics Validation, Metrics? Test, string? TestFingerprint,
        double TrainingSeconds, int ActiveNeurons, int ActiveLinks, int AllocatedNeurons, int AllocatedLinks,
        double? InferenceMsPerImage, string Runtime,
        Metrics? PruneSourceValidation, int? PruneSourceNodes, int? PruneSourceLinks);

    public static async Task<int> Run(string[] args, CancellationToken token)
    {
        var options = new Dictionary<string, string>(StringComparer.Ordinal);
        string[] values = ["source", "output", "data-dir", "mode", "train-count", "validation-count",
            "epochs", "hours", "batch-size", "learning-rate", "extra-hidden", "extra-fan-in", "shift", "test-dir", "prune-from", "prune-fraction", "prune-method"];
        for (int i = 0; i < args.Length; i++)
        {
            if (!args[i].StartsWith("--", StringComparison.Ordinal)) throw new ArgumentException("Expected --option.");
            string name = args[i][2..];
            if (name == "download-test")
            {
                if (!options.TryAdd(name, "true")) throw new ArgumentException("Duplicate --download-test.");
                continue;
            }
            if (!values.Contains(name) || i + 1 >= args.Length || args[i+1].StartsWith("--", StringComparison.Ordinal)
                || !options.TryAdd(name, args[++i])) throw new ArgumentException($"Unknown, duplicate or incomplete option --{name}.");
        }
        string Get(string name, string fallback) => options.GetValueOrDefault(name, fallback);
        int Int(string name, int fallback) => int.Parse(Get(name, fallback.ToString(CultureInfo.InvariantCulture)), CultureInfo.InvariantCulture);
        double Double(string name, double fallback) => double.Parse(Get(name, fallback.ToString(CultureInfo.InvariantCulture)), CultureInfo.InvariantCulture);
        if (!options.TryGetValue("source", out var sourcePath)) throw new ArgumentException("hybrid requires --source <evolution-checkpoint.json>.");
        string directory = Path.GetFullPath(Get("output", "runs/hybrid"));
        Directory.CreateDirectory(directory);
        using var runLock = new FileStream(Path.Combine(directory, ".lock"), FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None);
        Checkpoint source = CheckpointStore.Load(sourcePath);
        Champion champion = source.Champion ?? throw new InvalidDataException("Source has no evolved champion.");
        var c = source.Config;
        string mode = Get("mode", "evolved");
        int train = Int("train-count", c.TrainCount), validation = Int("validation-count", c.ValidationCount);
        int epochs = Int("epochs", 30), batch = Int("batch-size", 128);
        double lr = Double("learning-rate", 0.01), hours = Double("hours", 2);
        int extra = Int("extra-hidden", 128), fan = Int("extra-fan-in", 64), shift = Int("shift", 0);
        bool expansion = mode is "expanded" or "expanded-random";
        bool pruning = mode == "pruned";
        if (mode is not ("evolved" or "random" or "expanded" or "expanded-random" or "pruned") ||
            epochs < 1 || epochs > 10000 || batch < 1 || batch > train ||
            !double.IsFinite(lr) || lr <= 0 || !double.IsFinite(hours) || hours <= 0 ||
            shift < 0 || shift >= c.Resolution || shift > 3)
            throw new ArgumentException("Invalid hybrid experiment options.");
        if (!expansion && !pruning && shift != 0) throw new ArgumentException("Augmentation is an explicitly expanded or pruned-graph variant.");
        if (!expansion) { extra = 0; fan = 0; }
        static string Hash(string path)
        {
            using var stream = File.OpenRead(path);
            return Convert.ToHexString(SHA256.HashData(stream)).ToLowerInvariant();
        }
        string sourceHash = Hash(sourcePath);
        State? pruneSource = null;
        string? pruneHash = null, pruneMethod = null;
        double? pruneFraction = null;
        int? pruneTarget = null;
        if (pruning)
        {
            if (!options.TryGetValue("prune-from", out var path) || !options.ContainsKey("prune-fraction"))
                throw new ArgumentException("Pruned mode requires --prune-from <hybrid-checkpoint.json> and --prune-fraction.");
            pruneSource = JsonSerializer.Deserialize<State>(File.ReadAllText(path), CheckpointStore.Json)
                ?? throw new InvalidDataException("Invalid expanded source checkpoint.");
            var pc = pruneSource.Config;
            if (pc.Mode is not ("expanded" or "expanded-random") || pc.SourceSha256 != sourceHash ||
                pc.Seed != c.Seed || pc.Resolution != c.Resolution || pc.TrainCount != train ||
                pc.ValidationCount != validation || pc.Shift != shift || pruneSource.BestEpoch < 0 ||
                pruneSource.BestEpoch > pruneSource.Epoch)
                throw new InvalidDataException("Pruning must use the exact expanded source, original checkpoint, split and augmentation.");
            pruneHash = Hash(path);
            pruneFraction = Double("prune-fraction", 0);
            pruneMethod = Get("prune-method", "magnitude");
            if (!double.IsFinite(pruneFraction.Value) || pruneFraction <= 0 || pruneFraction > 1 ||
                pruneMethod is not ("magnitude" or "random"))
                throw new ArgumentException("Invalid pruning policy.");
            pruneSource.Best.Validate();
            pruneTarget = (int)Math.Floor(new GraphEvaluator(pruneSource.Best).ActiveLinks * pruneFraction.Value);
        }
        else if (options.ContainsKey("prune-from") || options.ContainsKey("prune-fraction") || options.ContainsKey("prune-method"))
            throw new ArgumentException("Pruning options require --mode pruned.");
        var settings = new Settings(sourceHash, c.Seed, c.Resolution, train, validation, mode, extra, fan, batch, lr, shift,
            pruneHash, pruneFraction, pruneMethod, pruneTarget);
        MnistDataset dataset = MnistDataset.Load(Get("data-dir", "legacy/Mnist"), "train");
        if (dataset.Fingerprint != source.TrainFingerprint) throw new InvalidDataException("Source dataset fingerprint mismatch.");
        bool sameSplit = train == c.TrainCount && validation == c.ValidationCount;
        var data = sameSplit ? dataset.Split(train, validation, c.Resolution, c.Seed)
            : dataset.ExtendTopologySplit(c.TrainCount, c.ValidationCount, train, validation, c.Resolution, c.Seed);
        if (sameSplit)
        {
            var reproduced = Scoring.Measure(new GraphEvaluator(champion.Genome), data.Validation, token);
            if (reproduced.Correct != champion.Validation.Correct || Math.Abs(reproduced.Loss - champion.Validation.Loss) > 1e-5)
                throw new InvalidDataException("Source champion does not reproduce its recorded validation result.");
        }
        string statePath = Path.Combine(directory, "hybrid-checkpoint.json");
        State state;
        if (File.Exists(statePath))
        {
            state = JsonSerializer.Deserialize<State>(File.ReadAllText(statePath), CheckpointStore.Json) ??
                throw new InvalidDataException("Invalid hybrid checkpoint.");
            if (state.Config != settings || state.Epoch > epochs) throw new InvalidDataException("Hybrid checkpoint settings differ.");
        }
        else
        {
            var initial = champion.Genome;
            var originalValidation = Scoring.Measure(new GraphEvaluator(initial), data.Validation, token);
            Metrics? pruneSourceValidation = null;
            int? pruneSourceNodes = null, pruneSourceLinks = null;
            if (pruneSource is not null)
            {
                var trained = new GraphEvaluator(pruneSource.Best);
                pruneSourceValidation = Scoring.Measure(trained, data.Validation, token);
                if (pruneSourceValidation.Correct != pruneSource.BestValidation.Correct ||
                    Math.Abs(pruneSourceValidation.Loss - pruneSource.BestValidation.Loss) > 1e-5)
                    throw new InvalidDataException("Expanded champion does not reproduce its recorded validation result.");
                pruneSourceNodes = trained.ActiveNeurons;
                pruneSourceLinks = trained.ActiveLinks;
                initial = HybridTopology.Prune(pruneSource.Best, pruneFraction!.Value, pruneMethod!, c.Seed);
            }
            if (expansion) initial = HybridTopology.Expand(initial, extra, fan, c.Seed);
            if (mode is "random" or "expanded-random") initial = HybridTopology.Randomize(initial, c.Seed);
            var validator = new GraphEvaluator(initial);
            var starting = Scoring.Measure(validator, data.Validation, token);
            state = new State(settings, 0, initial, new SparseAdam(initial).Optimizer(), initial, 0,
                starting, originalValidation, starting, 0, ImmutableArray<EpochResult>.Empty,
                pruneSourceValidation, pruneSourceNodes, pruneSourceLinks);
            Save(directory, state, "initialized", null, null, null);
        }
        var trainer = new SparseAdam(state.Current, state.Optimizer);
        Console.WriteLine($"Hybrid {mode}; resolution={c.Resolution}; seed={c.Seed}; samples={train}/{validation}; source={state.SourceValidation.Accuracy:P2}; start={state.StartingValidation.Accuracy:P2}; active {trainer.ActiveNeurons} nodes/{trainer.ActiveLinks} links; epoch {state.Epoch}/{epochs}.");
        var timer = Stopwatch.StartNew();
        double previousSeconds = state.TrainingSeconds;
        int[] order = Enumerable.Range(0, data.Train.Length).ToArray();
        float[] shifted = new float[c.Resolution * c.Resolution];
        try
        {
            for (int epoch = state.Epoch + 1; epoch <= epochs; epoch++)
            {
                if (timer.Elapsed.TotalHours >= hours) break;
                // Epoch RNG independent of previous runtime/order, so interrupted runs resume exactly.
                for (int j = 0; j < order.Length; j++) order[j] = j;
                var random = RandomSource.For(c.Seed, checked(100000000 + epoch));
                random.Shuffle(order.AsSpan());
                double loss = 0;
                bool timedOut = false;
                for (int j = 0; j < order.Length; j++)
                {
                    if ((j % batch) == 0)
                    {
                        token.ThrowIfCancellationRequested();
                        if (timer.Elapsed.TotalHours >= hours) { timedOut = true; break; }
                    }
                    var sample = data.Train[order[j]];
                    if (shift == 0) loss += trainer.Accumulate(sample.Pixels.Span, sample.Label);
                    else
                    {
                        int dx = random.Next(2 * shift + 1) - shift, dy = random.Next(2 * shift + 1) - shift;
                        Translate(sample.Pixels.Span, shifted, c.Resolution, dx, dy);
                        loss += trainer.Accumulate(shifted, sample.Label);
                    }
                    if (((j + 1) % batch) == 0 || j + 1 == order.Length) trainer.Apply(lr);
                }
                // Discard incomplete epoch; state remains the exact last completed epoch.
                if (timedOut) break;
                var current = trainer.Export(); current.Validate();
                var measured = Scoring.Measure(new GraphEvaluator(current), data.Validation, token);
                double elapsed = previousSeconds + timer.Elapsed.TotalSeconds;
                state = state with { Epoch = epoch, Current = current, Optimizer = trainer.Optimizer(),
                    TrainingSeconds = elapsed, Progress = state.Progress.Add(new EpochResult(epoch, loss / order.Length, measured, elapsed)) };
                if (measured.Loss < state.BestValidation.Loss)
                    state = state with { Best = current, BestValidation = measured, BestEpoch = epoch };
                Save(directory, state, "training", null, null, null);
                Console.WriteLine($"epoch {epoch}: train loss={loss/order.Length:F6}; val acc={measured.Accuracy:P2} F1={measured.MacroF1:P2} CE={measured.Loss:F6}; best epoch={state.BestEpoch} acc={state.BestValidation.Accuracy:P2}");
            }
            // Record only complete training epochs. Official test is unavailable during selection.
            string status = state.Epoch >= epochs ? "complete-validation-only" : "paused-time-limit";
            Metrics? test = null;
            double? inference = null;
            string? fingerprint = null;
            if (options.ContainsKey("download-test"))
            {
                string testDir = Get("test-dir", "data/test");
                await OfficialTest.Download(testDir, token);
                var official = MnistDataset.Load(testDir, "t10k");
                if (official.Count != 10000 || official.Rows != 28 || official.Columns != 28)
                    throw new InvalidDataException("Unexpected official test dimensions.");
                var testSamples = official.All(c.Resolution);
                var model = new GraphEvaluator(state.Best);
                test = Scoring.Measure(model, testSamples, token);
                inference = Scoring.InferenceMilliseconds(model, testSamples);
                fingerprint = official.Fingerprint;
                status = state.Epoch >= epochs ? "complete" : "paused-time-limit-tested";
            }
            Save(directory, state, status, test, inference, fingerprint);
            Console.WriteLine("FINAL_HYBRID_SUMMARY " + File.ReadAllText(Path.Combine(directory, "summary.json")));
            return 0;
        }
        catch (OperationCanceledException)
        {
            Save(directory, state, "paused", null, null, null);
            throw;
        }
    }

    private static void Translate(ReadOnlySpan<float> input, Span<float> output, int size, int dx, int dy)
    {
        output.Clear();
        for (int y = 0; y < size; y++)
            for (int x = 0; x < size; x++)
            {
                int sx = x - dx, sy = y - dy;
                if ((uint)sx < (uint)size && (uint)sy < (uint)size) output[y * size + x] = input[sy * size + sx];
            }
    }

    private static void Save(string directory, State state, string status, Metrics? test, double? inference, string? fingerprint)
    {
        CheckpointStore.WriteJson(Path.Combine(directory, "hybrid-checkpoint.json"), state);
        CheckpointStore.WriteJson(Path.Combine(directory, "best-genome.json"), state.Best);
        var evaluator = new GraphEvaluator(state.Best);
        CheckpointStore.WriteJson(Path.Combine(directory, "summary.json"), new Summary(status, state.Config,
            state.Epoch, state.BestEpoch, state.SourceValidation, state.StartingValidation, state.BestValidation,
            test, fingerprint, state.TrainingSeconds, evaluator.ActiveNeurons, evaluator.ActiveLinks,
            state.Best.Nodes.Length, state.Best.LinkCount, inference, Environment.Version.ToString(),
            state.PruneSourceValidation, state.PruneSourceNodes, state.PruneSourceLinks));
        var csv = new StringBuilder("epoch,train_loss,validation_accuracy,validation_macro_precision,validation_macro_recall,validation_macro_f1,validation_loss,completed_training_seconds\n");
        foreach (var e in state.Progress)
            csv.Append(FormattableString.Invariant($"{e.Epoch},{e.TrainLoss:R},{e.Validation.Accuracy:R},{e.Validation.MacroPrecision:R},{e.Validation.MacroRecall:R},{e.Validation.MacroF1:R},{e.Validation.Loss:R},{e.Seconds:R}\n"));
        CheckpointStore.WriteText(Path.Combine(directory, "progress.csv"), csv.ToString());
    }
}

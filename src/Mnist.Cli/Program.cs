using System.Diagnostics;
using System.Globalization;
using Mnist.Core;

namespace Mnist.Cli;

internal static class Program
{
    public static async Task<int> Main(string[] args)
    {
        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
        CultureInfo.CurrentUICulture = CultureInfo.InvariantCulture;
        using var cancel = new CancellationTokenSource();
        Console.CancelKeyPress += (_, e) => { e.Cancel = true; cancel.Cancel(); };
        try
        {
            var options = new Options(args);
            if (options.Command == "help")
            {
                Console.WriteLine("""
                    MNIST sparse graph evolution (.NET 10).
                    train --output runs/experiment --generations 1000 --workers 0 --download-test
                    resume --output runs/experiment --generations 2000 --workers 0 --download-test
                    benchmark --population 64 --train-count 2000 --validation-count 500 --batch-size 500 --workers 0
                    Training configuration: --resolution 14 --train-count 10000 --validation-count 2000
                       --batch-size 1000 --population 128 --seed 12345 --initial-fan-in 8
                       --max-hidden 128 --max-links 2048 --link-penalty 0.0001
                       --baseline-hidden 32 --baseline-epochs 8
                    Run controls: --data-dir legacy/Mnist --test-dir data/test --checkpoint-every 100
                       --checkpoint-seconds 60 --workers 0 (auto; 1 sequential) --validation-only
                    """);
                return 0;
            }
            if (options.Command == "benchmark") return Benchmark(options, cancel.Token);
            return await Run(options, cancel.Token);
        }
        catch (OperationCanceledException) { Console.WriteLine("Cancelled."); return 130; }
        catch (Exception ex) { Console.Error.WriteLine(ex.Message); return 1; }
    }

    private static int Benchmark(Options options, CancellationToken token)
    {
        ExperimentConfig config = options.Config();
        MnistDataset dataset = MnistDataset.Load(options.String("data-dir", "legacy/Mnist"), "train");
        DataSplit data = dataset.Split(config.TrainCount, config.ValidationCount, config.Resolution, config.Seed);
        var population = Evolution.Initialize(config, data.Fingerprint).Population;
        Sample[] samples = Evolution.Batch(data.Train, config.BatchSize, config.Seed, 0);
        // Warm both execution modes before taking two matched measurements.
        int workers = options.Workers();
        _ = Evolution.EvaluatePopulation(population, samples, 1, token);
        _ = Evolution.EvaluatePopulation(population, samples, workers, token);
        // Full-workload warmup for tiered compilation, alternate ordering.
        var ratios = new List<double>();
        for (int repeat = 1; repeat <= 3; repeat++)
        {
            (Fitness[] seq, double t1) sequential;
            (Fitness[] par, double t2) parallel;
            if (repeat % 2 == 0) { parallel = Measure(workers); sequential = Measure(1); }
            else { sequential = Measure(1); parallel = Measure(workers); }
            var (seq, t1) = sequential;
            var (par, t2) = parallel;
            ratios.Add(t1 / t2);
            bool same = seq.SequenceEqual(par) && Evolution.Rank(seq, config.LinkPenalty).SequenceEqual(Evolution.Rank(par, config.LinkPenalty));
            Console.WriteLine($"repeat {repeat}: {population.Length} genomes × {samples.Length} images; workers={workers} CPU={Environment.ProcessorCount} seq={t1:F2}ms par={t2:F2}ms speedup={t1 / t2:F2} same_scores={same}");
            if (!same) return 2;
        }
        Console.WriteLine($"median speedup={ratios.Order().ElementAt(1):F2}");
        return 0;
        (Fitness[], double) Measure(int count)
        {
            var sw = Stopwatch.StartNew();
            Fitness[] result = Evolution.EvaluatePopulation(population, samples, count, token);
            return (result, sw.Elapsed.TotalMilliseconds);
        }
    }

    private static async Task<int> Run(Options options, CancellationToken token)
    {
        string directory = Path.GetFullPath(options.String("output", "runs/experiment"));
        Directory.CreateDirectory(directory);
        using var runLock = new FileStream(Path.Combine(directory, ".lock"), FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None);
        string file = Path.Combine(directory, "checkpoint.json");
        bool resume = options.Command == "resume";
        if (!resume && !File.Exists(file) && new[] { "best.json", "baseline.json", "progress.csv", "summary.json", "result.zip" }
            .Any(name => File.Exists(Path.Combine(directory, name))))
            throw new IOException("Output contains experiment files but no checkpoint. Use another output directory.");
        if (resume != File.Exists(file))
            throw new IOException(resume ? "No checkpoint in output directory." : "Output already has a checkpoint; use resume or another output directory.");
        int workers = options.Workers(), every = options.Int("checkpoint-every", 100), seconds = options.Int("checkpoint-seconds", 60);
        if (every < 1 || seconds < 1) throw new ArgumentException("Checkpoint intervals must be positive.");
        Checkpoint? state = resume ? CheckpointStore.Load(file) : null;
        ExperimentConfig config = state?.Config ?? options.Config();
        config.Validate();
        int target = options.Int("generations", resume ? checked(state!.NextGeneration + 1000) : 1000);
        if (target < 1 || target > 1_000_000 || target < (state?.NextGeneration ?? 0))
            throw new ArgumentException("--generations is the absolute target; it cannot be below the saved generation.");
        MnistDataset dataset = MnistDataset.Load(options.String("data-dir", "legacy/Mnist"), "train");
        DataSplit data = dataset.Split(config.TrainCount, config.ValidationCount, config.Resolution, config.Seed);
        if (state != null && state.TrainFingerprint != data.Fingerprint)
            throw new InvalidDataException("Training data fingerprint differs; use the original dataset.");
        state ??= Evolution.Initialize(config, data.Fingerprint);
        Results.Save(directory, state, workers);
        Console.WriteLine($"seed={config.Seed} resolution={config.Resolution} train={data.Train.Length} validation={data.Validation.Length} pop={config.Population} batch={config.BatchSize} workers={workers} CPU={Environment.ProcessorCount} start={state.NextGeneration} target={target}");
        Console.WriteLine($"External orientation (*): {Results.Reference.Name} accuracy={Results.Reference.Accuracy:P2}; P/R/F1=n/a; different test set, non-comparable.");
        var sinceSave = Stopwatch.StartNew();
        try
        {
            if (state.Baseline == null)
            {
                Console.WriteLine("Training dense baseline on same train/validation split...");
                var baseline = DenseTraining.Train(data, config.BaselineHidden, config.BaselineEpochs, config.Seed, token,
                    (epoch, metrics) => Console.WriteLine($"baseline epoch {epoch} val {Results.MetricsLine(metrics)}"));
                state = state with { Baseline = baseline };
                Results.Save(directory, state, workers);
                sinceSave.Restart();
            }
            while (state.NextGeneration < target)
            {
                token.ThrowIfCancellationRequested();
                // Commit only a fully completed generation. Cancellation inside Advance
                // leaves the previous immutable state intact.
                state = Evolution.Advance(state, data, workers, token);
                GenerationReport g = state.Progress[^1];
                Console.WriteLine($"gen {g.Generation}: train acc={g.BestTraining.Accuracy:P2}; val {Results.MetricsLine(g.ChampionValidation)} | baseline val {Results.MetricsLine(state.Baseline!.Validation)} | ref acc={Results.Reference.Accuracy:P2}* | active {g.ActiveNeurons} nodes/{g.ActiveLinks} links | {g.Seconds:F3}s");
                if (state.NextGeneration % every == 0 || sinceSave.Elapsed.TotalSeconds >= seconds)
                {
                    Results.Save(directory, state, workers);
                    sinceSave.Restart();
                    Console.WriteLine($"checkpoint {state.NextGeneration} saved");
                }
            }
            // Persist completed evolution before any network/test evaluation.
            Results.Save(directory, state, workers);
            string testDir = options.String("test-dir", "data/test");
            if (options.Flag("download-test")) await OfficialTest.Download(testDir, token);
            Sample[]? test = null;
            string? fingerprint = null;
            if (!options.Flag("validation-only") && OfficialTest.IsVerified(testDir))
            {
                var testData = MnistDataset.Load(testDir, "t10k");
                if (testData.Count != 10000 || testData.Rows != 28 || testData.Columns != 28)
                    throw new InvalidDataException("Unexpected official MNIST test dimensions.");
                test = testData.All(config.Resolution);
                fingerprint = testData.Fingerprint;
            }
            else Console.WriteLine(options.Flag("validation-only") ? "Validation-only run; official test deliberately excluded." : "Official test not present/verified. Only validation is reported; use --download-test to obtain verified data.");
            Results.Save(directory, state, workers, test == null ? "complete-validation-only" : "complete", test, fingerprint, token);
            Console.WriteLine($"Share {Path.Combine(directory, "result.zip")}.");
            return 0;
        }
        catch (OperationCanceledException)
        {
            Results.Save(directory, state, workers, "paused");
            Console.WriteLine("Saved the last complete generation; use resume to continue.");
            return 130;
        }
    }
}

using System.Globalization;
using Mnist.Core;

namespace Mnist.Cli;

internal sealed class Options
{
    private readonly Dictionary<string, string> _values = new(StringComparer.Ordinal);
    public string Command { get; }
    public Options(string[] args)
    {
        Command = args.Length == 0 ? "help" : args[0];
        if (Command is "-h" or "--help") Command = "help";
        if (Command is not ("train" or "resume" or "benchmark" or "visualize" or "shift-test" or "help"))
            throw new ArgumentException($"Unknown command: {Command}");
        string[] common = ["output", "data-dir", "generations", "workers", "checkpoint-every", "checkpoint-seconds", "report-every", "hours", "test-dir", "download-test", "validation-only", "visualize-best", "packed-batch"];
        string[] defining = ["seed", "resolution", "train-count", "validation-count", "population", "batch-size", "elite-fraction",
            "initial-fan-in", "max-hidden", "max-links", "max-fan-in", "link-penalty", "accuracy-weight", "baseline-hidden", "baseline-epochs",
            "weight-step", "large-weight-step", "weight-edit-divisor", "structure-rate", "activation", "aggregation", "features", "neuron-birth", "local-radius", "training-shift-pixels", "hard-example-fraction", "adaptive-mutation", "accuracy-first-champion"];
        var allowed = new HashSet<string>(Command switch
        {
            "visualize" => ["output", "hide-direct"],
            "shift-test" => ["output", "test-dir", "download-test"],
            "resume" => common,
            _ => common.Concat(defining)
        });
        for (int i = 1; i < args.Length; i++)
        {
            if (!args[i].StartsWith("--", StringComparison.Ordinal)) throw new ArgumentException($"Expected option, got {args[i]}.");
            string name = args[i][2..];
            if (!allowed.Contains(name) || _values.ContainsKey(name))
                throw new ArgumentException($"Unknown, duplicate or immutable option --{name}.");
            if (name is "download-test" or "validation-only" or "visualize-best" or "hide-direct" or "adaptive-mutation" or "accuracy-first-champion" or "packed-batch") { _values.Add(name, "true"); continue; }
            if (++i == args.Length || args[i].StartsWith("--", StringComparison.Ordinal))
                throw new ArgumentException($"Missing value for --{name}.");
            _values.Add(name, args[i]);
        }
        if (Flag("validation-only") && Flag("download-test")) throw new ArgumentException("Choose validation-only or download-test.");
    }

    public string String(string name, string fallback) => _values.GetValueOrDefault(name, fallback);
    public int Int(string name, int fallback) => int.Parse(String(name, fallback.ToString(CultureInfo.InvariantCulture)), CultureInfo.InvariantCulture);
    public ulong ULong(string name, ulong fallback) => ulong.Parse(String(name, fallback.ToString(CultureInfo.InvariantCulture)), CultureInfo.InvariantCulture);
    public double Double(string name, double fallback) => double.Parse(String(name, fallback.ToString(CultureInfo.InvariantCulture)), CultureInfo.InvariantCulture);
    public bool Flag(string name) => _values.ContainsKey(name);

    public int Workers()
    {
        int count = Int("workers", 0);
        if (count < 0 || count > 1024) throw new ArgumentException("--workers must be 0 (auto) or 1–1024.");
        return count == 0 ? Environment.ProcessorCount : count;
    }

    public ExperimentConfig Config()
    {
        string activation = String("activation", "mixed").ToLowerInvariant();
        string aggregation = String("aggregation", "sum").ToLowerInvariant();
        Activation? fixedActivation = activation switch
        {
            "mixed" or "extended" => null,
            "linear" => Activation.Linear, "tanh" => Activation.Tanh, "relu" => Activation.Relu,
            "leakyrelu" => Activation.LeakyRelu, "softsign" => Activation.Softsign, "sigmoid" => Activation.Sigmoid,
            _ => throw new ArgumentException("Unknown --activation.")
        };
        Aggregation fixedAggregation = aggregation switch
        {
            "sum" or "mixed" or "extended" => Aggregation.Sum, "mean" => Aggregation.Mean,
            "max" => Aggregation.Max, "min" => Aggregation.Min,
            "absdiff" => Aggregation.AbsDifference, "product" => Aggregation.Product,
            _ => throw new ArgumentException("Unknown --aggregation.")
        };
        NeuronBirthMode birth = String("neuron-birth", "split").ToLowerInvariant() switch
        {
            "split" => NeuronBirthMode.SplitLink, "parallel" => NeuronBirthMode.Parallel,
            _ => throw new ArgumentException("Unknown --neuron-birth.")
        };
        var config = new ExperimentConfig(Seed: ULong("seed", 12345), Resolution: Int("resolution", 14),
            TrainCount: Int("train-count", 10000), ValidationCount: Int("validation-count", 2000),
            Population: Int("population", 128), BatchSize: Int("batch-size", 1000),
            LinkPenalty: Double("link-penalty", 0.00001), BaselineHidden: Int("baseline-hidden", 32),
            BaselineEpochs: Int("baseline-epochs", 8),
            Limits: new GraphLimits(Int("initial-fan-in", 8), Int("max-hidden", 128), Int("max-links", 2048), Flag("max-fan-in") ? Int("max-fan-in", 0) : null),
            Mutation: new MutationSettings((float)Double("weight-step", 0.22), (float)Double("large-weight-step", 0.8),
                Int("weight-edit-divisor", 12), (float)Double("structure-rate", 0.65), fixedActivation, activation == "extended",
                fixedAggregation, aggregation is "mixed" or "extended", birth, aggregation == "extended", LocalRadius: Int("local-radius", 0)),
            Features: String("features", "raw").ToLowerInvariant() switch
            {
                "raw" => InputFeatureMode.Raw,
                "center" => InputFeatureMode.Center,
                "deskew" => InputFeatureMode.Deskew,
                "hog" => InputFeatureMode.Hog,
                "deskew-hog" => InputFeatureMode.DeskewHog,
                _ => throw new ArgumentException("Unknown --features.")
            }, EliteFraction: Double("elite-fraction", 0.10), AccuracyWeight: Double("accuracy-weight", 0), TrainingShiftPixels: Int("training-shift-pixels", 0),
            HardExampleFraction: Double("hard-example-fraction", 0), AdaptiveMutation: Flag("adaptive-mutation"),
            AccuracyFirstChampion: Flag("accuracy-first-champion"));
        config.Validate();
        return config;
    }
}

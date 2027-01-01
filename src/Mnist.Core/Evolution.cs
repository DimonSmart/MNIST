using System.Collections.Immutable;
using System.Diagnostics;
using System.Text.Json.Serialization;

namespace Mnist.Core;

public sealed record ExperimentConfig(
    ulong Seed = 12345, int Resolution = 14, int TrainCount = 10000, int ValidationCount = 2000,
    int Population = 128, int BatchSize = 1000, double LinkPenalty = 0.00001,
    int BaselineHidden = 32, int BaselineEpochs = 8, GraphLimits? Limits = null, MutationSettings? Mutation = null,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)] InputFeatureMode Features = InputFeatureMode.Raw,
    double EliteFraction = 0.10,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)] double AccuracyWeight = 0,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)] int TrainingShiftPixels = 0,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)] double HardExampleFraction = 0,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)] bool AdaptiveMutation = false,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)] bool AccuracyFirstChampion = false)
{
    public GraphLimits GraphLimits => Limits ?? new GraphLimits();
    public MutationSettings MutationOptions => Mutation ?? MutationSettings.Default;
    internal int EliteCount => Math.Max(1, (int)Math.Floor(Population * EliteFraction));
    public void Validate()
    {
        if (Resolution < 1 || Resolution > 28 || TrainCount < 10 || ValidationCount < 10 ||
            TrainCount + (long)ValidationCount > 60000 || Population < 4 || Population > 4096 ||
            BatchSize < 10 || BatchSize > TrainCount || !double.IsFinite(LinkPenalty) || LinkPenalty < 0 ||
            LinkPenalty > 1 || !double.IsFinite(AccuracyWeight) || AccuracyWeight < 0 || AccuracyWeight > 100 || !double.IsFinite(EliteFraction) || EliteFraction <= 0 || EliteFraction > 0.5 ||
            EliteCount + Math.Max(1, Population / 20) + 1 >= Population || BaselineHidden < 0 || BaselineHidden > 1024 || BaselineEpochs < 1 || BaselineEpochs > 1000)
            throw new ArgumentException("Invalid experiment configuration.");
        InputFeatures.Validate(Resolution, Features);
        if (!double.IsFinite(HardExampleFraction) || HardExampleFraction < 0 || HardExampleFraction > 0.75)
            throw new ArgumentException("Hard example fraction must be in [0, 0.75].");
        if (TrainingShiftPixels < 0 || TrainingShiftPixels > 3 ||
            (TrainingShiftPixels > 0 && (Features != InputFeatureMode.Raw || Resolution != 28)))
            throw new ArgumentException("Training translations require raw 28x28 input; choose 0–3 pixels.");
        GraphLimits.Validate(Resolution * Resolution);
        MutationOptions.Validate();
        if (MutationOptions.LocalRadius > 0 && (Features != InputFeatureMode.Raw || MutationOptions.LocalRadius >= Resolution))
            throw new ArgumentException("Local-radius requires raw square pixels and a radius smaller than resolution.");
    }
}

public sealed record Champion(Genome Genome, Metrics Validation, int Generation, int ActiveNeurons, int ActiveLinks)
{
    public double Objective(double penalty, double accuracyWeight = 0) =>
        Validation.Loss + penalty * ActiveLinks + accuracyWeight * (1 - Validation.Accuracy);
}

public sealed record SizeRange(int Min, double Mean, int Max)
{
    internal static SizeRange Of(IEnumerable<int> values)
    {
        int min = int.MaxValue, max = 0, count = 0;
        long total = 0;
        foreach (int value in values)
        {
            min = Math.Min(min, value);
            max = Math.Max(max, value);
            total += value;
            count++;
        }
        return count == 0 ? new SizeRange(0, 0, 0) : new SizeRange(min, (double)total / count, max);
    }
}

public sealed record MutationCounts(int MutatedChildren, int HiddenGrew, int HiddenShrank, int LinksGrew, int LinksShrank);

public sealed record StructureStats(SizeRange Hidden, SizeRange AllocatedLinks,
    SizeRange ActiveNeurons, SizeRange ActiveLinks, MutationCounts Mutations, SizeRange? FanIn = null);

public sealed record GenerationReport(int Generation, Fitness BestTraining, double TrainingObjective,
    Metrics ChampionValidation, int ChampionGeneration, int ActiveNeurons, int ActiveLinks,
    int AllocatedNeurons, int AllocatedLinks, double Seconds, StructureStats? Structure = null,
    double? CumulativeEvolutionSeconds = null, double? WallSeconds = null);

public sealed record Checkpoint(int SchemaVersion, ExperimentConfig Config, string TrainFingerprint,
    int NextGeneration, ImmutableArray<Genome> Population, Champion? Champion,
    BaselineResult? Baseline, ImmutableArray<GenerationReport> Progress, double EvolutionSeconds,
    int ReportEvery = 1, GenerationReport? LastReport = null, double RunWallSeconds = 0)
{
    public const int Version = 1;
    public GenerationReport? Latest => LastReport ?? (Progress.IsDefaultOrEmpty ? null : Progress[^1]);

    public Checkpoint StampWall(double seconds)
    {
        if (!double.IsFinite(seconds) || seconds < RunWallSeconds)
            throw new ArgumentOutOfRangeException(nameof(seconds));
        if (Latest is not GenerationReport report) return this with { RunWallSeconds = seconds };
        var stamped = report with { WallSeconds = seconds };
        return this with
        {
            RunWallSeconds = seconds, LastReport = stamped,
            Progress = !Progress.IsEmpty && Progress[^1].Generation == stamped.Generation
                ? Progress.SetItem(Progress.Length - 1, stamped) : Progress
        };
    }

    public void Validate()
    {
        if (SchemaVersion != Version || Config == null || string.IsNullOrEmpty(TrainFingerprint) ||
            NextGeneration < 0 || Population.IsDefault || Progress.IsDefault ||
            Population.Length != Config.Population || Progress.Length > NextGeneration || ReportEvery < 1 ||
            (NextGeneration == 0 ? Latest is not null : Latest?.Generation != NextGeneration || Progress.IsEmpty) ||
            (NextGeneration == 0) != (Champion == null) ||
            !double.IsFinite(EvolutionSeconds) || EvolutionSeconds < 0 || !double.IsFinite(RunWallSeconds) || RunWallSeconds < 0)
            throw new InvalidDataException("Invalid or incompatible checkpoint.");
        Config.Validate();
        int inputs = Config.Resolution * Config.Resolution;
        foreach (Genome genome in Population)
        {
            if (genome.InputCount != inputs) throw new InvalidDataException("Checkpoint input size mismatch.");
            genome.Validate(Config.GraphLimits.MaxHidden, Config.GraphLimits.MaxLinks, Config.GraphLimits.FanInLimit);
        }
        if (Champion is not null)
        {
            if (Champion.Genome.InputCount != inputs || Champion.Generation < 1 || Champion.Generation > NextGeneration)
                throw new InvalidDataException("Invalid checkpoint champion.");
            Champion.Genome.Validate(Config.GraphLimits.MaxHidden, Config.GraphLimits.MaxLinks, Config.GraphLimits.FanInLimit);
            var compiled = new GraphEvaluator(Champion.Genome);
            if (compiled.ActiveNeurons != Champion.ActiveNeurons || compiled.ActiveLinks != Champion.ActiveLinks)
                throw new InvalidDataException("Checkpoint champion complexity mismatch.");
        }
        for (int i = 0; i < Progress.Length; i++)
            if (Progress[i].Generation < 1 || Progress[i].Generation > NextGeneration ||
                (i == 0 ? Progress[i].Generation != 1 : Progress[i].Generation <= Progress[i - 1].Generation))
                throw new InvalidDataException("Checkpoint history mismatch.");
        if (Baseline is not null && (Baseline.Model.InputCount != inputs ||
            Baseline.Model.Hidden != Config.BaselineHidden || Baseline.CompletedEpochs != Config.BaselineEpochs))
            throw new InvalidDataException("Checkpoint baseline mismatch.");
    }
}

public static class Evolution
{
    public static Checkpoint Initialize(ExperimentConfig config, string trainFingerprint)
    {
        config.Validate();
        var random = RandomSource.For(config.Seed, 0);
        var population = ImmutableArray.CreateBuilder<Genome>(config.Population);
        for (int i = 0; i < config.Population; i++)
            population.Add(GenomeEvolution.Create(config.Resolution * config.Resolution, config.GraphLimits, ref random, config.MutationOptions.LocalRadius));
        return new Checkpoint(Checkpoint.Version, config, trainFingerprint, 0, population.MoveToImmutable(),
            null, null, ImmutableArray<GenerationReport>.Empty, 0);
    }

    public static Fitness[] EvaluatePopulation(ImmutableArray<Genome> population, Sample[] samples, int workers, CancellationToken token = default, bool packedBatch = false)
    {
        if (workers < 1) throw new ArgumentOutOfRangeException(nameof(workers));
        var scores = new Fitness[population.Length];
        // Pack once; the same immutable transpose is safely shared by workers.
        using PackedSamples? packed = packedBatch && System.Numerics.Vector.IsHardwareAccelerated
            ? new PackedSamples(samples, token) : null;
        // Score slot i is exclusively owned by iteration i. No scheduler-dependent RNG.
        void Evaluate(int i)
        {
            var evaluator = new GraphEvaluator(population[i]);
            scores[i] = packed == null ? Scoring.Evaluate(evaluator, samples, token) : evaluator.EvaluatePacked(packed, token);
        }
        if (workers == 1)
            for (int i = 0; i < population.Length; i++) Evaluate(i);
        else
            Parallel.For(0, population.Length, new ParallelOptions { MaxDegreeOfParallelism = workers, CancellationToken = token }, Evaluate);
        return scores;
    }

    public static int[] Rank(Fitness[] scores, double penalty, double accuracyWeight = 0) => Enumerable.Range(0, scores.Length)
        .OrderBy(i => scores[i].Objective(penalty, accuracyWeight)).ThenByDescending(i => scores[i].Accuracy).ThenBy(i => i).ToArray();

    public static Sample[] Batch(Sample[] train, int size, ulong seed, int generation)
    {
        if (size == train.Length) return train;
        var random = RandomSource.For(seed, checked(generation * 2 + 1));
        int[] order = Enumerable.Range(0, train.Length).ToArray();
        for (int i = 0; i < size; i++)
        {
            int j = i + random.Next(order.Length - i);
            (order[i], order[j]) = (order[j], order[i]);
        }
        return order.Take(size).Select(i => train[i]).ToArray();
    }

    // The first uniform portion comes from the exact historical sampler. The
    // remaining slots pick difficult examples from a larger disjoint TRAINING
    // candidate pool, scored by the prior validation champion (no gradients).
    // Recomputed each generation from checkpoint state; no extra mutable RNG.
    public static Sample[] HardExampleBatch(Sample[] train, int size, ulong seed, int generation,
        Champion? champion, double fraction, CancellationToken token = default)
    {
        int hard = (int)Math.Floor(size * fraction);
        if (champion is null || hard == 0 || size == train.Length)
            return Batch(train, size, seed, generation);
        int uniform = size - hard;
        int poolSize = (int)Math.Min(train.Length, (long)size * 2);
        Sample[] pool = Batch(train, poolSize, seed, generation);
        // When a pool covers the entire train set Batch returns its original
        // order; explicitly shuffle that exceptional case deterministically.
        if (poolSize == train.Length)
        {
            pool = (Sample[])pool.Clone();
            var random = RandomSource.For(seed, checked(generation * 2 + 1));
            random.Shuffle(pool.AsSpan());
        }
        var evaluator = new GraphEvaluator(champion.Genome);
        Span<float> logits = stackalloc float[Genome.Classes];
        var ranked = new (double Loss, int Index)[poolSize - uniform];
        for (int i = uniform; i < poolSize; i++)
        {
            if ((i & 63) == 0) token.ThrowIfCancellationRequested();
            Sample sample = pool[i];
            evaluator.Predict(sample.Pixels.Span, logits);
            ranked[i - uniform] = (Scoring.CrossEntropy(logits, sample.Label), i);
        }
        Array.Sort(ranked, static (a, b) =>
        {
            int byLoss = b.Loss.CompareTo(a.Loss);
            return byLoss != 0 ? byLoss : a.Index.CompareTo(b.Index);
        });
        var result = new Sample[size];
        Array.Copy(pool, result, uniform);
        for (int i = 0; i < hard; i++) result[uniform + i] = pool[ranked[i].Index];
        return result;
    }

    // A deterministic scale ladder: mostly refinement while still improving,
    // and more broad-search offspring after a validation-objective plateau.
    // Existing structural mutation probabilities/topology remain untouched.
    public static MutationSettings MutationForChild(MutationSettings basis, bool adaptive,
        int generationsSinceChampion, int child)
    {
        if (!adaptive) return basis;
        float factor = generationsSinceChampion < 5000
            ? (child % 4 == 3 ? 1f : 0.5f)
            : ((child % 4) switch { 0 => 0.5f, 3 => 2f, _ => 1f });
        return basis with
        {
            WeightStep = Math.Min(8f, basis.WeightStep * factor),
            LargeWeightStep = Math.Min(8f, basis.LargeWeightStep * factor)
        };
    }

    public static bool PreferChampion(Champion candidate, Champion incumbent, ExperimentConfig config)
    {
        if (config.AccuracyFirstChampion)
        {
            // Accuracy is primary; smooth cross-entropy guides ties. Size is
            // deliberately tertiary and cannot beat a more accurate model.
            int byCorrect = candidate.Validation.Correct.CompareTo(incumbent.Validation.Correct);
            if (byCorrect != 0) return byCorrect > 0;
            int byLoss = candidate.Validation.Loss.CompareTo(incumbent.Validation.Loss);
            if (byLoss != 0) return byLoss < 0;
            return candidate.ActiveLinks < incumbent.ActiveLinks;
        }
        return candidate.Objective(config.LinkPenalty, config.AccuracyWeight) <
            incumbent.Objective(config.LinkPenalty, config.AccuracyWeight);
    }

    public static Checkpoint Advance(Checkpoint state, DataSplit data, int workers, CancellationToken token = default, bool packedBatch = false)
    {
        var config = state.Config;
        if (data.Fingerprint != state.TrainFingerprint || data.Train.Length != config.TrainCount ||
            data.Validation.Length != config.ValidationCount)
            throw new InvalidDataException("The data split does not match the checkpoint.");
        var timer = Stopwatch.StartNew();
        int generation = checked(state.NextGeneration + 1);
        Sample[] batch = HardExampleBatch(data.Train, config.BatchSize, config.Seed, generation,
            state.Champion, config.HardExampleFraction, token);
        batch = PixelTranslation.TrainingBatch(batch, config.Resolution, config.TrainingShiftPixels, config.Seed, generation);
        // All scores recomputed for the current batch, even for elites.
        Fitness[] scores = EvaluatePopulation(state.Population, batch, workers, token, packedBatch);
        int[] rank = Rank(scores, config.LinkPenalty, config.AccuracyWeight);
        Champion? champion = state.Champion;
        // Only validation selects the retained model. Official test is not accessible here.
        foreach (int i in rank.Take(Math.Min(3, rank.Length)))
        {
            token.ThrowIfCancellationRequested();
            var evaluator = new GraphEvaluator(state.Population[i]);
            Metrics metrics = Scoring.Measure(evaluator, data.Validation, token);
            var candidate = new Champion(state.Population[i], metrics, generation, evaluator.ActiveNeurons, evaluator.ActiveLinks);
            if (champion == null || PreferChampion(candidate, champion, config))
                champion = candidate;
        }
        champion = champion ?? throw new InvalidOperationException("No champion produced.");
        // New population constructed solely from immutable genomes. Generation-specific seed
        // makes interrupted/resumed and scheduling variants identical.
        var random = RandomSource.For(config.Seed, checked(generation * 2 + 2));
        var next = ImmutableArray.CreateBuilder<Genome>(config.Population);
        int elites = config.EliteCount;
        for (int i = 0; i < elites; i++) next.Add(state.Population[rank[i]]);
        if (next.Count < config.Population - 1) next.Add(champion.Genome);
        int immigrants = Math.Max(1, config.Population / 20);
        int mutated = 0, hiddenGrew = 0, hiddenShrank = 0, linksGrew = 0, linksShrank = 0;
        while (next.Count < config.Population - immigrants)
        {
            token.ThrowIfCancellationRequested();
            int a = random.Next(rank.Length / 2), b = random.Next(rank.Length / 2);
            Genome parent = state.Population[rank[Math.Min(a, b)]];
            var mutation = MutationForChild(config.MutationOptions, config.AdaptiveMutation, generation - champion.Generation, mutated);
            Genome child = GenomeEvolution.Mutate(parent, config.GraphLimits, ref random, mutation);
            // Validate at compilation too; fail loudly rather than repair malformed topology.
            child.Validate(config.GraphLimits.MaxHidden, config.GraphLimits.MaxLinks, config.GraphLimits.FanInLimit);
            mutated++;
            if (child.HiddenCount > parent.HiddenCount) hiddenGrew++;
            if (child.HiddenCount < parent.HiddenCount) hiddenShrank++;
            if (child.LinkCount > parent.LinkCount) linksGrew++;
            if (child.LinkCount < parent.LinkCount) linksShrank++;
            next.Add(child);
        }
        while (next.Count < config.Population)
            next.Add(GenomeEvolution.Create(config.Resolution * config.Resolution, config.GraphLimits, ref random, config.MutationOptions.LocalRadius));
        // Distribution describes the evaluated population, transition counts describe
        // actual mutated offspring generated for the next generation (not selection).
        var structure = new StructureStats(SizeRange.Of(state.Population.Select(g => g.HiddenCount)),
            SizeRange.Of(state.Population.Select(g => g.LinkCount)),
            SizeRange.Of(scores.Select(f => f.ActiveNeurons)),
            SizeRange.Of(scores.Select(f => f.ActiveLinks)),
            new MutationCounts(mutated, hiddenGrew, hiddenShrank, linksGrew, linksShrank),
            config.GraphLimits.MaxFanIn.HasValue ? SizeRange.Of(state.Population.SelectMany(g => g.Nodes).Select(n => n.Inputs.Length)) : null);
        timer.Stop();
        var report = new GenerationReport(generation, scores[rank[0]], scores[rank[0]].Objective(config.LinkPenalty, config.AccuracyWeight),
            champion.Validation, champion.Generation, champion.ActiveNeurons, champion.ActiveLinks,
            champion.Genome.Nodes.Length, champion.Genome.LinkCount, timer.Elapsed.TotalSeconds, structure,
            state.EvolutionSeconds + timer.Elapsed.TotalSeconds);
        return state with
        {
            NextGeneration = generation, Population = next.MoveToImmutable(), Champion = champion,
            Progress = generation == 1 || generation % state.ReportEvery == 0 ? state.Progress.Add(report) : state.Progress,
            LastReport = report, EvolutionSeconds = state.EvolutionSeconds + report.Seconds
        };
    }
}

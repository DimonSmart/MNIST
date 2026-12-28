using System.Text.Json;
using Mnist.Core;
using Xunit;

namespace Mnist.Tests;

public sealed class EvolutionTests
{
    private static DataSplit Synthetic(int copies = 4)
    {
        Sample[] Make(int n) => Enumerable.Range(0, n * 10).Select(i =>
        {
            var pixels = new float[16]; pixels[i % 10] = 1;
            return new Sample(pixels, (byte)(i % 10));
        }).ToArray();
        return new DataSplit(Make(copies), Make(2), "fixture");
    }

    private static ExperimentConfig Config => new(Seed: 42, Resolution: 4, TrainCount: 40,
        ValidationCount: 20, Population: 12, BatchSize: 20, BaselineHidden: 8, BaselineEpochs: 6,
        Limits: new GraphLimits(3, 12, 100));

    [Fact]
    public void SequentialAndParallelEvaluationAndRankingAreIdentical()
    {
        var data = Synthetic();
        var checkpoint = Evolution.Initialize(Config, data.Fingerprint);
        Sample[] batch = Evolution.Batch(data.Train, Config.BatchSize, Config.Seed, 0);
        Fitness[] seq = Evolution.EvaluatePopulation(checkpoint.Population, batch, 1);
        Fitness[] par = Evolution.EvaluatePopulation(checkpoint.Population, batch, 4);
        Assert.Equal(seq, par);
        Assert.Equal(Evolution.Rank(seq, Config.LinkPenalty), Evolution.Rank(par, Config.LinkPenalty));
    }

    [Fact]
    public void CheckpointRoundTripAndResumeMatchUninterruptedEvolution()
    {
        var data = Synthetic();
        var whole = Evolution.Initialize(Config, data.Fingerprint);
        var partial = whole;
        for (int i = 0; i < 6; i++) whole = Evolution.Advance(whole, data, 1);
        for (int i = 0; i < 3; i++) partial = Evolution.Advance(partial, data, 4);
        string directory = Directory.CreateTempSubdirectory("mnist-test-").FullName;
        try
        {
            string filename = Path.Combine(directory, "checkpoint.json");
            CheckpointStore.Save(filename, partial);
            byte[] original = File.ReadAllBytes(filename);
            Assert.Throws<InvalidDataException>(() => CheckpointStore.Save(filename, partial with { SchemaVersion = 0 }));
            Assert.Equal(original, File.ReadAllBytes(filename));
            // Older v1 checkpoints have no optional structure telemetry.
            var oldJson = System.Text.Json.Nodes.JsonNode.Parse(original)!.AsObject();
            foreach (var row in oldJson["progress"]!.AsArray())
            {
                row!.AsObject().Remove("structure");
                row.AsObject().Remove("cumulativeEvolutionSeconds");
                row.AsObject().Remove("wallSeconds");
            }
            oldJson["config"]!.AsObject().Remove("mutation");
            oldJson["config"]!.AsObject().Remove("selection");
            oldJson.Remove("lastReport");
            oldJson.Remove("reportEvery");
            oldJson.Remove("runWallSeconds");
            string oldFile = Path.Combine(directory, "old.json");
            File.WriteAllText(oldFile, oldJson.ToJsonString());
            var oldCheckpoint = CheckpointStore.Load(oldFile);
            Assert.All(oldCheckpoint.Progress, g => Assert.Null(g.Structure));
            Assert.Equal(1, oldCheckpoint.ReportEvery);
            Assert.Equal(MutationSettings.Default, oldCheckpoint.Config.MutationOptions);
            Assert.Equal(SelectionSettings.Default, oldCheckpoint.Config.SelectionOptions);
            var advanced = Evolution.Advance(oldCheckpoint, data, 2);
            Assert.NotNull(advanced.Progress[^1].Structure);
            partial = CheckpointStore.Load(filename);
            for (int i = 3; i < 6; i++) partial = Evolution.Advance(partial, data, 2);
            string Canon(object v) => JsonSerializer.Serialize(v, CheckpointStore.Json);
            Assert.Equal(Canon(whole.Population), Canon(partial.Population));
            Assert.Equal(Canon(whole.Champion!), Canon(partial.Champion!));
            Assert.Equal(Canon(whole.Progress.Select(x => x with { Seconds = 0, CumulativeEvolutionSeconds = null, WallSeconds = null })),
                Canon(partial.Progress.Select(x => x with { Seconds = 0, CumulativeEvolutionSeconds = null, WallSeconds = null })));
            Assert.Equal(6, partial.NextGeneration);
            Assert.Throws<InvalidDataException>(() => Evolution.Advance(partial, data with { Fingerprint = "other" }, 1));
        }
        finally { Directory.Delete(directory, recursive: true); }
    }

    [Fact]
    public void EvolutionReportsActualStructuralChangesAndRespectsCaps()
    {
        var config = Config with { Population = 20, Limits = new GraphLimits(3, 5, 50) };
        var data = Synthetic();
        Checkpoint checkpoint = Evolution.Initialize(config, data.Fingerprint);
        for (int i = 0; i < 80; i++) checkpoint = Evolution.Advance(checkpoint, data, 4);
        var stats = checkpoint.Progress.Select(g => g.Structure!).ToArray();
        Assert.All(stats, s =>
        {
            Assert.InRange(s.Hidden.Max, 0, 5);
            Assert.InRange(s.AllocatedLinks.Max, 10, 50);
            Assert.True(s.ActiveLinks.Max <= s.AllocatedLinks.Max);
            Assert.True(s.ActiveNeurons.Max <= s.Hidden.Max + Genome.Classes);
            Assert.True(s.Mutations.MutatedChildren >= s.Mutations.HiddenGrew + s.Mutations.HiddenShrank);
            Assert.True(s.Mutations.MutatedChildren >= s.Mutations.LinksGrew + s.Mutations.LinksShrank);
        });
        Assert.True(stats.Sum(s => s.Mutations.HiddenGrew) > 0);
        Assert.True(stats.Sum(s => s.Mutations.HiddenShrank) > 0);
        Assert.True(stats.Sum(s => s.Mutations.LinksGrew) > 0);
        Assert.True(stats.Sum(s => s.Mutations.LinksShrank) > 0);

        config = config with { Limits = new GraphLimits(3, 0, 30) };
        checkpoint = Evolution.Initialize(config, data.Fingerprint);
        for (int i = 0; i < 30; i++) checkpoint = Evolution.Advance(checkpoint, data, 1);
        Assert.All(checkpoint.Progress, g =>
        {
            Assert.Equal(0, g.Structure!.Hidden.Max);
            Assert.Equal(0, g.Structure.Mutations.HiddenGrew);
            Assert.InRange(g.Structure.AllocatedLinks.Max, 10, 30);
        });
    }

    [Fact]
    public void MutationRateCanDisableStructuralEditsAndDefaultMatchesLegacySequence()
    {
        var limits = new GraphLimits(3, 10, 100);
        var random = new RandomSource(42);
        Genome original = GenomeEvolution.Create(16, limits, ref random);
        var first = new RandomSource(123);
        var second = new RandomSource(123);
        var a = original; var b = original;
        for (int i = 0; i < 100; i++)
        {
            a = GenomeEvolution.Mutate(a, limits, ref first);
            b = GenomeEvolution.Mutate(b, limits, ref second, MutationSettings.Default);
        }
        Assert.Equal(JsonSerializer.Serialize(a, CheckpointStore.Json), JsonSerializer.Serialize(b, CheckpointStore.Json));
        var settings = new MutationSettings(0.08f, 0.28f, 48, 0);
        Genome current = original;
        for (int i = 0; i < 100; i++)
        {
            current = GenomeEvolution.Mutate(current, limits, ref random, settings);
            Assert.Equal(original.Nodes.Select(n => n.Id), current.Nodes.Select(n => n.Id));
            Assert.Equal(original.Nodes.SelectMany(n => n.Inputs.Select(l => l.Source)),
                current.Nodes.SelectMany(n => n.Inputs.Select(l => l.Source)));
        }
        Assert.Throws<ArgumentException>(() => new MutationSettings(StructureRate: 1.1f).Validate());
    }

    [Fact]
    public void SparseProgressRetainsLatestAndDoesNotChangeSearch()
    {
        var data = Synthetic();
        Checkpoint dense = Evolution.Initialize(Config, data.Fingerprint);
        Checkpoint sparse = dense with { ReportEvery = 5 };
        for (int i = 0; i < 13; i++)
        {
            dense = Evolution.Advance(dense, data, 1);
            sparse = Evolution.Advance(sparse, data, 4);
        }
        Assert.Equal(new[] { 1, 5, 10 }, sparse.Progress.Select(x => x.Generation));
        Assert.Equal(13, sparse.Latest!.Generation);
        sparse.Validate();
        Assert.Equal(JsonSerializer.Serialize(dense.Population, CheckpointStore.Json),
            JsonSerializer.Serialize(sparse.Population, CheckpointStore.Json));
        Assert.Equal(JsonSerializer.Serialize(dense.Champion, CheckpointStore.Json),
            JsonSerializer.Serialize(sparse.Champion, CheckpointStore.Json));
        string directory = Directory.CreateTempSubdirectory("mnist-sparse-").FullName;
        try
        {
            string filename = Path.Combine(directory, "checkpoint.json");
            CheckpointStore.Save(filename, sparse);
            sparse = CheckpointStore.Load(filename);
            Assert.Equal(13, sparse.Latest!.Generation);
            Assert.Equal(5, sparse.ReportEvery);
            sparse = Evolution.Advance(sparse, data, 1);
            Assert.Equal(14, sparse.Latest!.Generation);
            Assert.Equal(3, sparse.Progress.Length);
        }
        finally { Directory.Delete(directory, recursive: true); }
    }

    [Fact]
    public void OptionalSelectionPreservesDefaultAndChangesOffspringCounts()
    {
        var data = Synthetic();
        var implicitDefaults = Evolution.Initialize(Config, data.Fingerprint);
        var explicitDefaults = Evolution.Initialize(Config with { Selection = SelectionSettings.Default }, data.Fingerprint);
        for (int i = 0; i < 10; i++)
        {
            implicitDefaults = Evolution.Advance(implicitDefaults, data, 1);
            explicitDefaults = Evolution.Advance(explicitDefaults, data, 4);
        }
        Assert.Equal(JsonSerializer.Serialize(implicitDefaults.Population, CheckpointStore.Json),
            JsonSerializer.Serialize(explicitDefaults.Population, CheckpointStore.Json));
        Assert.Equal(JsonSerializer.Serialize(implicitDefaults.Champion, CheckpointStore.Json),
            JsonSerializer.Serialize(explicitDefaults.Champion, CheckpointStore.Json));
        var selection = new SelectionSettings(.25, .25, 1, 4, 5, false);
        var custom = Config with { Selection = selection };
        var first = Evolution.Initialize(custom, data.Fingerprint);
        var second = Evolution.Initialize(custom, data.Fingerprint);
        first = Evolution.Advance(first, data, 1);
        second = Evolution.Advance(second, data, 4);
        Assert.Equal(6, first.Latest!.Structure!.Mutations.MutatedChildren);
        Assert.Equal(12, first.Population.Length);
        Assert.Equal(JsonSerializer.Serialize(first.Population, CheckpointStore.Json),
            JsonSerializer.Serialize(second.Population, CheckpointStore.Json));
        Assert.Throws<ArgumentException>(() => (Config with { Selection = new SelectionSettings(.7, .4) }).Validate());
        Assert.Throws<ArgumentException>(() => (Config with { Selection = new SelectionSettings(TournamentSize: 0) }).Validate());
    }

    [Fact]
    public void AnnealingIsGenerationDependentAndSurvivesCheckpointResume()
    {
        var schedule = new MutationSettings(.08f, .28f, WeightHalfLife: 2);
        Assert.Equal(.08f, schedule.ForGeneration(1).WeightStep);
        Assert.Equal(.04f, schedule.ForGeneration(3).WeightStep, 6);
        Assert.Equal(.01f, schedule.ForGeneration(100).WeightStep, 6);
        Assert.Same(MutationSettings.Default, MutationSettings.Default.ForGeneration(100));
        var data = Synthetic();
        var config = Config with { Mutation = schedule, Selection = new SelectionSettings(.2, 0, .3, 3, 5) };
        var whole = Evolution.Initialize(config, data.Fingerprint);
        var part = whole;
        for (int i = 0; i < 6; i++) whole = Evolution.Advance(whole, data, 1);
        for (int i = 0; i < 3; i++) part = Evolution.Advance(part, data, 4);
        part = JsonSerializer.Deserialize<Checkpoint>(JsonSerializer.Serialize(part, CheckpointStore.Json), CheckpointStore.Json)!;
        part.Validate();
        Assert.Equal(schedule, part.Config.Mutation);
        Assert.Equal(config.Selection, part.Config.Selection);
        for (int i = 3; i < 6; i++) part = Evolution.Advance(part, data, 2);
        Assert.Equal(JsonSerializer.Serialize(whole.Population, CheckpointStore.Json),
            JsonSerializer.Serialize(part.Population, CheckpointStore.Json));
    }

    [Fact]
    public void SeededHiddenGraphsAndUniformEdgeMutationAreValid()
    {
        var limits = new GraphLimits(3, 10, 100, 8, 5);
        var mutation = new MutationSettings(HiddenActivation: Activation.Sigmoid, UniformLinkEdits: true);
        var random = new RandomSource(42);
        Genome g = GenomeEvolution.Create(16, limits, ref random, mutation);
        Assert.Equal(5, g.HiddenCount);
        Assert.Equal(45, g.LinkCount);
        Assert.All(g.Nodes.Take(g.HiddenCount), n => Assert.Equal(Activation.Sigmoid, n.Activation));
        Assert.All(g.Nodes.Skip(g.HiddenCount), n => Assert.Contains(n.Inputs, link => link.Source >= 26));
        for (int i = 0; i < 200; i++)
        {
            g.Validate(limits.MaxHidden, limits.MaxLinks, limits.FanInLimit);
            g = GenomeEvolution.Mutate(g, limits, ref random, mutation);
        }
        Assert.Throws<ArgumentException>(() => new GraphLimits(8, 16, 100, 8, 8).Validate(16));
    }

    [Fact]
    public void CancellationLeavesOriginalCheckpointIntact()
    {
        var data = Synthetic();
        var checkpoint = Evolution.Initialize(Config, data.Fingerprint);
        using var cts = new CancellationTokenSource();
        cts.Cancel();
        Assert.ThrowsAny<OperationCanceledException>(() => Evolution.Advance(checkpoint, data, 4, cts.Token));
        Assert.Equal(0, checkpoint.NextGeneration);
        Assert.Empty(checkpoint.Progress);
        Assert.Null(checkpoint.Champion);
    }

    [Fact]
    public void DenseBaselineLearnsTenClasses()
    {
        DataSplit data = Synthetic(20);
        BaselineResult result = DenseTraining.Train(data, 0, 20, 42);
        Assert.True(result.Validation.Accuracy > .95);
        Assert.True(result.Validation.MacroF1 > .95);
        Assert.Equal(160, new DenseEvaluator(result.Model).ActiveLinks);
        BaselineResult mlp = DenseTraining.Train(data, 12, 40, 42);
        Assert.True(mlp.Validation.Accuracy > .9);
    }

    [Fact]
    public void CrossEntropyRewardsCorrectClassAndNeverNegativeScore()
    {
        float[] good = [5, -5, -5, -5, -5, -5, -5, -5, -5, -5];
        float[] bad = [-5, 5, -5, -5, -5, -5, -5, -5, -5, -5];
        double goodLoss = Scoring.CrossEntropy(good, 0), badLoss = Scoring.CrossEntropy(bad, 0);
        Assert.True(goodLoss >= 0);
        Assert.True(badLoss > goodLoss);
        Assert.Equal(0, Scoring.Predict(good));
        Assert.Equal(1, Scoring.Predict(bad));
    }

    [Fact]
    public void MacroMetricsDoNotHideMissingClasses()
    {
        var matrix = new int[100];
        for (int i = 0; i < 10; i++) matrix[i * 10] = 1;
        Metrics m = Metrics.FromConfusion(matrix, 1);
        Assert.Equal(.1, m.Accuracy, 10);
        Assert.Equal(.01, m.MacroPrecision, 10);
        Assert.Equal(.1, m.MacroRecall, 10);
        Assert.Equal((2.0 / 11) / 10, m.MacroF1, 10);
        Assert.Equal(0, m.PerClass[1].F1);
    }
}

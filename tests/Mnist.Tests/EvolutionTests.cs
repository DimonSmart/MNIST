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
            partial = CheckpointStore.Load(filename);
            for (int i = 3; i < 6; i++) partial = Evolution.Advance(partial, data, 2);
            string Canon(object v) => JsonSerializer.Serialize(v, CheckpointStore.Json);
            Assert.Equal(Canon(whole.Population), Canon(partial.Population));
            Assert.Equal(Canon(whole.Champion!), Canon(partial.Champion!));
            Assert.Equal(Canon(whole.Progress.Select(x => x with { Seconds = 0 })),
                Canon(partial.Progress.Select(x => x with { Seconds = 0 })));
            Assert.Equal(6, partial.NextGeneration);
            Assert.Throws<InvalidDataException>(() => Evolution.Advance(partial, data with { Fingerprint = "other" }, 1));
        }
        finally { Directory.Delete(directory, recursive: true); }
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

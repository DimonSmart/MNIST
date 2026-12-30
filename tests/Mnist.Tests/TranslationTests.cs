using System.Text.Json;
using Mnist.Core;
using Xunit;

namespace Mnist.Tests;

public sealed class TranslationTests
{
    [Theory]
    [InlineData(1, 0, new float[] { 0,1,2, 0,4,5, 0,7,8 })]
    [InlineData(-1, 0, new float[] { 2,3,0, 5,6,0, 8,9,0 })]
    [InlineData(0, 1, new float[] { 0,0,0, 1,2,3, 4,5,6 })]
    [InlineData(0, -1, new float[] { 4,5,6, 7,8,9, 0,0,0 })]
    [InlineData(1, -1, new float[] { 0,4,5, 0,7,8, 0,0,0 })]
    [InlineData(-2, 2, new float[] { 0,0,0, 0,0,0, 3,0,0 })]
    public void ShiftMovesOriginalPixelsAndZeroPads(int dx, int dy, float[] expected)
    {
        float[] original = [1,2,3,4,5,6,7,8,9];
        var sample = new Sample(original, 7);
        Sample shifted = PixelTranslation.Shift(sample, 3, dx, dy);
        Assert.Equal(expected, shifted.Pixels.ToArray());
        Assert.Equal(sample.Label, shifted.Label);
        Assert.Equal(new float[] { 1,2,3,4,5,6,7,8,9 }, original);
    }

    [Fact]
    public void BatchDeterministicAndContainsOriginalsAndTranslatedSamples()
    {
        var image = new float[784]; image[14 * 28 + 14] = 1;
        var batch = Enumerable.Range(0, 1000).Select(i => new Sample(image, (byte)(i % 10))).ToArray();
        Assert.Same(batch, PixelTranslation.TrainingBatch(batch, 28, 0, 42, 3));
        Sample[] a = PixelTranslation.TrainingBatch(batch, 28, 2, 42, 3);
        Sample[] b = PixelTranslation.TrainingBatch(batch, 28, 2, 42, 3);
        Sample[] c = PixelTranslation.TrainingBatch(batch, 28, 2, 42, 4);
        int clean = 0, changed = 0;
        var positions = new HashSet<int>();
        for (int i = 0; i < batch.Length; i++)
        {
            Assert.Equal(a[i].Pixels.ToArray(), b[i].Pixels.ToArray());
            Assert.Equal(batch[i].Label, a[i].Label);
            int index = Array.IndexOf(a[i].Pixels.ToArray(), 1);
            positions.Add(index);
            Assert.InRange(index % 28, 12, 16);
            Assert.InRange(index / 28, 12, 16);
            if (ReferenceEquals(batch[i], a[i])) clean++;
            if (!a[i].Pixels.Span.SequenceEqual(c[i].Pixels.Span)) changed++;
        }
        Assert.InRange(clean, 400, 600);
        Assert.Equal(25, positions.Count);
        Assert.True(changed > 300);
        Assert.Equal(1, image[14 * 28 + 14]);
        Assert.Equal(1, image.Sum());
    }

    [Fact]
    public void ResumeWithTranslationUsesSameGenerationAndMatchesParallelism()
    {
        Sample[] Make(int count) => Enumerable.Range(0, count).Select(i =>
        {
            var pixels = new float[784]; pixels[(10 + i % 10) * 28 + 14] = 1;
            return new Sample(pixels, (byte)(i % 10));
        }).ToArray();
        var data = new DataSplit(Make(20), Make(10), "fixture");
        var config = new ExperimentConfig(Seed: 42, Resolution: 28, TrainCount: 20,
            ValidationCount: 10, Population: 12, BatchSize: 20, Limits: new GraphLimits(3, 12, 100),
            TrainingShiftPixels: 2);
        var start = Evolution.Initialize(config, data.Fingerprint);
        var a = start; var b = start;
        for (int i = 0; i < 4; i++) a = Evolution.Advance(a, data, 1);
        for (int i = 0; i < 2; i++) b = Evolution.Advance(b, data, 4);
        b = JsonSerializer.Deserialize<Checkpoint>(JsonSerializer.Serialize(b, CheckpointStore.Json), CheckpointStore.Json)!;
        b.Validate();
        Assert.Equal(2, b.Config.TrainingShiftPixels);
        for (int i = 2; i < 4; i++) b = Evolution.Advance(b, data, 4);
        Assert.Equal(JsonSerializer.Serialize(a.Population, CheckpointStore.Json), JsonSerializer.Serialize(b.Population, CheckpointStore.Json));
        Assert.Equal(JsonSerializer.Serialize(a.Champion, CheckpointStore.Json), JsonSerializer.Serialize(b.Champion, CheckpointStore.Json));
        Assert.Equal(1, data.Train[0].Pixels.Span[10 * 28 + 14]);
        Assert.Throws<ArgumentException>(() => (config with { Resolution = 14 }).Validate());
        Assert.Throws<ArgumentException>(() => (config with { Features = InputFeatureMode.Center }).Validate());
    }
}

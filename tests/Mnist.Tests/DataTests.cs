using System.Buffers.Binary;
using System.IO.Compression;
using Mnist.Core;
using Xunit;

namespace Mnist.Tests;

public sealed class DataTests
{
    [Fact]
    public void IdxRowMajorAndDisjointStratifiedSplit()
    {
        string directory = Directory.CreateTempSubdirectory("mnist-idx-").FullName;
        try
        {
            string images = Path.Combine(directory, "images.gz"), labels = Path.Combine(directory, "labels.gz");
            Write(images, [2051, 30, 2, 3], Enumerable.Range(0, 30).SelectMany(i =>
                new byte[] { (byte)i, (byte)(i + 1), (byte)(i + 2), (byte)(i + 3), (byte)(i + 4), (byte)(i + 5) }).ToArray());
            Write(labels, [2049, 30], Enumerable.Range(0, 30).Select(i => (byte)(i % 10)).ToArray());
            var data = MnistDataset.Read(images, labels);
            Assert.Equal(30, data.Count);
            // 2×3 → 2×2; each row is reduced independently.
            Assert.Equal(new[] { 0f, 1.5f / 255, 3f / 255, 4.5f / 255 }, data.Get(0, 2).Pixels.ToArray());
            DataSplit split = data.Split(20, 10, 2, 42);
            Assert.Equal(20, split.Train.Length);
            Assert.Equal(10, split.Validation.Length);
            Assert.Equal(10, split.Train.Select(x => x.Label).Distinct().Count());
            Assert.Equal(10, split.Validation.Select(x => x.Label).Distinct().Count());
            Assert.Empty(split.Train.Select(x => x.Pixels.Span[0]).Intersect(split.Validation.Select(x => x.Pixels.Span[0])));
            Assert.Equal(split.Train.Select(x => x.Pixels.Span[0]), data.Split(20, 10, 2, 42).Train.Select(x => x.Pixels.Span[0]));
            Write(labels, [2049, 29], new byte[29]);
            Assert.Throws<InvalidDataException>(() => MnistDataset.Read(images, labels));
        }
        finally { Directory.Delete(directory, recursive: true); }
    }

    [Fact]
    public void OriginalResolutionRawPixelsRemainExactlyRowMajor()
    {
        string directory = Directory.CreateTempSubdirectory("mnist-raw28-").FullName;
        try
        {
            string images = Path.Combine(directory, "images.gz"), labels = Path.Combine(directory, "labels.gz");
            var pixels = Enumerable.Range(0, 784).Select(i => (byte)((i * 73 + 19) % 256)).ToArray();
            Write(images, [2051, 1, 28, 28], pixels);
            Write(labels, [2049, 1], [7]);
            var data = MnistDataset.Read(images, labels);
            var sample = data.Get(0, 28, InputFeatureMode.Raw);
            Assert.Equal(784, sample.Pixels.Length);
            Assert.Equal(pixels.Select(p => p / 255f).ToArray(), sample.Pixels.ToArray());
            Assert.Equal((byte)7, sample.Label);
        }
        finally { Directory.Delete(directory, recursive: true); }
    }

    [Fact]
    public void TruncatedAndInvalidLabelsAreRejected()
    {
        string directory = Directory.CreateTempSubdirectory("mnist-idx-").FullName;
        try
        {
            string images = Path.Combine(directory, "images.gz"), labels = Path.Combine(directory, "labels.gz");
            Write(images, [2051, 1, 2, 2], [1, 2, 3]);
            Write(labels, [2049, 1], [1]);
            Assert.Throws<EndOfStreamException>(() => MnistDataset.Read(images, labels));
            Write(images, [2051, 1, 2, 2], [1, 2, 3, 4]);
            Write(labels, [2049, 1], [10]);
            Assert.Throws<InvalidDataException>(() => MnistDataset.Read(images, labels));
        }
        finally { Directory.Delete(directory, recursive: true); }
    }

    private static void Write(string file, int[] header, byte[] bytes)
    {
        using var output = new GZipStream(File.Create(file), CompressionMode.Compress);
        Span<byte> value = stackalloc byte[4];
        foreach (int i in header) { BinaryPrimitives.WriteInt32BigEndian(value, i); output.Write(value); }
        output.Write(bytes);
    }
}

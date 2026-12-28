using System.Buffers.Binary;
using System.IO.Compression;
using System.Security.Cryptography;

namespace Mnist.Core;

public sealed record Sample(ReadOnlyMemory<float> Pixels, byte Label);
public sealed record DataSplit(Sample[] Train, Sample[] Validation, string Fingerprint);

public sealed class MnistDataset
{
    private readonly byte[] _pixels;
    private readonly byte[] _labels;
    public int Rows { get; }
    public int Columns { get; }
    public int Count => _labels.Length;
    public string Fingerprint { get; }

    private MnistDataset(byte[] pixels, byte[] labels, int rows, int columns, string fingerprint)
    {
        _pixels = pixels;
        _labels = labels;
        Rows = rows;
        Columns = columns;
        Fingerprint = fingerprint;
    }

    public static MnistDataset Load(string directory, string prefix)
    {
        string Find(string stem)
        {
            foreach (string name in new[] { stem + ".gz", stem + ".gzip", stem })
            {
                string path = Path.Combine(directory, name);
                if (File.Exists(path)) return path;
            }
            throw new FileNotFoundException($"Dataset file not found: {stem} in {directory}");
        }
        // Both conventional spellings: train-images-idx3-ubyte, train-images.idx3-ubyte.
        string FindKind(string kind, string suffix)
        {
            try { return Find($"{prefix}-{kind}-{suffix}"); }
            catch (FileNotFoundException) { return Find($"{prefix}-{kind}.{suffix}"); }
        }
        return Read(FindKind("images", "idx3-ubyte"), FindKind("labels", "idx1-ubyte"));
    }

    public static MnistDataset Read(string imageFile, string labelFile)
    {
        static Stream Open(string path)
        {
            var stream = File.OpenRead(path);
            if (path.EndsWith(".gz", StringComparison.OrdinalIgnoreCase) || path.EndsWith(".gzip", StringComparison.OrdinalIgnoreCase))
                return new GZipStream(stream, CompressionMode.Decompress);
            return stream;
        }
        static int Int(Stream stream)
        {
            Span<byte> bytes = stackalloc byte[4];
            stream.ReadExactly(bytes);
            return BinaryPrimitives.ReadInt32BigEndian(bytes);
        }
        static string Hash(string path)
        {
            using var stream = File.OpenRead(path);
            return Convert.ToHexString(SHA256.HashData(stream)).ToLowerInvariant();
        }
        using Stream images = Open(imageFile);
        using Stream labels = Open(labelFile);
        if (Int(images) != 2051 || Int(labels) != 2049) throw new InvalidDataException("Invalid IDX magic.");
        int count = Int(images);
        int rows = Int(images), cols = Int(images);
        if (Int(labels) != count || count < 1 || count > 100_000 || rows <= 0 || rows > 28 || cols <= 0 || cols > 28)
            throw new InvalidDataException("Invalid IDX dimensions or mismatched label count.");
        var pixels = new byte[checked(count * rows * cols)];
        var classIds = new byte[count];
        images.ReadExactly(pixels);
        labels.ReadExactly(classIds);
        if (images.ReadByte() != -1 || labels.ReadByte() != -1 || classIds.Any(x => x >= Genome.Classes))
            throw new InvalidDataException("Unexpected trailing IDX data or invalid label.");
        return new MnistDataset(pixels, classIds, rows, cols, Hash(imageFile) + ":" + Hash(labelFile));
    }

    public Sample Get(int index, int resolution)
    {
        if (index < 0 || index >= Count || resolution < 1 || resolution > Math.Min(Rows, Columns))
            throw new ArgumentOutOfRangeException(nameof(index));
        var result = new float[resolution * resolution];
        int offset = index * Rows * Columns;
        // Exact row-major indexing and deterministic box-average downsampling.
        for (int y = 0; y < resolution; y++)
            for (int x = 0; x < resolution; x++)
            {
                int sum = 0, count = 0;
                for (int row = y * Rows / resolution; row < (y + 1) * Rows / resolution; row++)
                    for (int col = x * Columns / resolution; col < (x + 1) * Columns / resolution; col++)
                    {
                        sum += _pixels[offset + row * Columns + col];
                        count++;
                    }
                result[y * resolution + x] = sum / (255f * count);
            }
        return new Sample(result, _labels[index]);
    }

    public DataSplit Split(int trainCount, int validationCount, int resolution, ulong seed)
    {
        var ids = SplitIndices(trainCount, validationCount, seed);
        return new DataSplit(ids.Train.Select(i => Get(i, resolution)).ToArray(),
            ids.Validation.Select(i => Get(i, resolution)).ToArray(), Fingerprint);
    }

    /// <summary>Reserve new validation images outside both data subsets used to select the source topology.</summary>
    public DataSplit ExtendTopologySplit(int oldTrain, int oldValidation, int trainCount, int validationCount,
        int resolution, ulong seed)
    {
        var old = SplitIndices(oldTrain, oldValidation, seed);
        if (trainCount < oldTrain + oldValidation || validationCount < Genome.Classes ||
            trainCount + (long)validationCount > Count)
            throw new ArgumentException("Expanded split must hold prior examples and fresh validation.");
        var used = old.Train.Concat(old.Validation).ToHashSet();
        int[][] remaining = Enumerable.Range(0, Genome.Classes)
            .Select(digit => Enumerable.Range(0, Count).Where(i => _labels[i] == digit && !used.Contains(i)).ToArray()).ToArray();
        int[] validationSizes = Allocate(validationCount, remaining.Select(x => x.Length).ToArray());
        var random = RandomSource.For(seed, -73);
        var validation = new List<int>(validationCount);
        for (int digit = 0; digit < Genome.Classes; digit++)
        {
            random.Shuffle(remaining[digit].AsSpan());
            validation.AddRange(remaining[digit].Take(validationSizes[digit]));
        }
        var heldOut = validation.ToHashSet();
        var extra = Enumerable.Range(0, Count).Where(i => !used.Contains(i) && !heldOut.Contains(i)).ToArray();
        random.Shuffle(extra.AsSpan());
        int[] trainIds = old.Train.Concat(old.Validation).Concat(extra.Take(trainCount - used.Count)).ToArray();
        int[] valIds = validation.ToArray();
        random.Shuffle(trainIds.AsSpan()); random.Shuffle(valIds.AsSpan());
        return new DataSplit(trainIds.Select(i => Get(i, resolution)).ToArray(),
            valIds.Select(i => Get(i, resolution)).ToArray(), Fingerprint);
    }

    private (int[] Train, int[] Validation) SplitIndices(int trainCount, int validationCount, ulong seed)
    {
        if (trainCount < Genome.Classes || validationCount < Genome.Classes || trainCount + (long)validationCount > Count)
            throw new ArgumentException("Train and validation require disjoint examples of every class.");
        var train = new List<int>(trainCount);
        var validation = new List<int>(validationCount);
        var random = RandomSource.For(seed, -1);
        int[][] byDigit = Enumerable.Range(0, Genome.Classes)
            .Select(digit => Enumerable.Range(0, Count).Where(i => _labels[i] == digit).ToArray()).ToArray();
        int[] validationSizes = Allocate(validationCount, byDigit.Select(x => x.Length - 1).ToArray());
        int[] trainSizes = Allocate(trainCount, byDigit.Select((x, i) => x.Length - validationSizes[i]).ToArray());
        for (int digit = 0; digit < Genome.Classes; digit++)
        {
            int[] indices = byDigit[digit];
            random.Shuffle(indices.AsSpan());
            int a = trainSizes[digit], b = validationSizes[digit];
            if (a + b > indices.Length)
                throw new ArgumentException($"Not enough examples for digit {digit}; reduce split sizes.");
            train.AddRange(indices.Take(a));
            validation.AddRange(indices.Skip(a).Take(b));
        }
        int[] trainIds = train.ToArray(), validationIds = validation.ToArray();
        random.Shuffle(trainIds.AsSpan()); random.Shuffle(validationIds.AsSpan());
        return (trainIds, validationIds);
    }

    // At least one of every class, then proportional allocation with largest remainders.
    private static int[] Allocate(int total, int[] capacities)
    {
        if (capacities.Any(x => x < 1) || capacities.Sum() < total || total < capacities.Length)
            throw new ArgumentException("Cannot give both splits every class.");
        int left = total - capacities.Length, available = capacities.Sum() - capacities.Length;
        var result = Enumerable.Repeat(1, capacities.Length).ToArray();
        if (left == 0) return result;
        var remainders = new long[capacities.Length];
        for (int i = 0; i < capacities.Length; i++)
        {
            long scaled = (long)left * (capacities[i] - 1);
            result[i] += (int)(scaled / available);
            remainders[i] = scaled % available;
        }
        foreach (int i in Enumerable.Range(0, capacities.Length).OrderByDescending(i => remainders[i]))
        {
            if (result.Sum() == total) break;
            if (result[i] < capacities[i]) result[i]++;
        }
        if (result.Sum() != total) throw new InvalidOperationException("Split allocation failed.");
        return result;
    }

    public Sample[] All(int resolution) => Enumerable.Range(0, Count).Select(i => Get(i, resolution)).ToArray();
}

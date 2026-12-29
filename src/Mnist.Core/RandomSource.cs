namespace Mnist.Core;

// SplitMix64: stable algorithm, independent of framework's Random implementation.
public struct RandomSource(ulong state)
{
    private ulong _state = state;
    public ulong NextUInt64()
    {
        ulong z = unchecked(_state += 0x9E3779B97F4A7C15UL);
        z = unchecked((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL);
        z = unchecked((z ^ (z >> 27)) * 0x94D049BB133111EBUL);
        return z ^ (z >> 31);
    }

    public int Next(int limit)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(limit);
        ulong bound = (ulong)limit;
        ulong threshold = unchecked(0UL - bound) % bound;
        ulong value;
        do value = NextUInt64(); while (value < threshold);
        return (int)(value % bound);
    }

    public float Unit() => (NextUInt64() >> 40) * (1f / 16777216);
    public float Signed(float scale) => (2 * Unit() - 1) * scale;

    public void Shuffle<T>(Span<T> data)
    {
        for (int i = data.Length - 1; i > 0; i--)
        {
            int j = Next(i + 1);
            (data[i], data[j]) = (data[j], data[i]);
        }
    }

    public static RandomSource For(ulong seed, int stream)
    {
        var random = new RandomSource(unchecked(seed + (ulong)stream * 0xD1342543DE82EF95UL));
        return new RandomSource(random.NextUInt64());
    }
}

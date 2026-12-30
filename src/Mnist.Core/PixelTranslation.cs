namespace Mnist.Core;

// Integer translations of the original pixel grid. Values leaving the image
// are discarded; new pixels are zero, never wrapped or interpolated.
public static class PixelTranslation
{
    public static Sample Shift(Sample source, int size, int dx, int dy)
    {
        if (size < 1 || size > 28 || source.Pixels.Length != size * size
            || dx <= -size || dx >= size || dy <= -size || dy >= size)
            throw new ArgumentException("Invalid translation dimensions.");
        if (dx == 0 && dy == 0) return source;
        var pixels = new float[source.Pixels.Length];
        int xStart = Math.Max(0, -dx), yStart = Math.Max(0, -dy);
        int width = size - Math.Abs(dx), height = size - Math.Abs(dy);
        for (int row = yStart; row < yStart + height; row++)
            source.Pixels.Span.Slice(row * size + xStart, width)
                .CopyTo(pixels.AsSpan((row + dy) * size + xStart + dx, width));
        return new Sample(pixels, source.Label);
    }

    // Half of the samples are translated, uniformly over all nonzero integer
    // displacements in [-radius,radius]^2. All candidate genomes in a generation
    // share this batch and the RNG stream is independent of sampling/mutation.
    public static Sample[] TrainingBatch(Sample[] batch, int size, int radius, ulong seed, int generation)
    {
        if (radius == 0) return batch;
        if (radius < 0 || radius >= size) throw new ArgumentOutOfRangeException(nameof(radius));
        var random = RandomSource.For(seed ^ 0xD6E8FEB86659FD93UL, generation);
        int side = 2 * radius + 1, center = radius * side + radius;
        var augmented = new Sample[batch.Length];
        for (int i = 0; i < batch.Length; i++)
        {
            if (random.Next(2) == 0)
            {
                augmented[i] = batch[i];
                continue;
            }
            int offset = random.Next(side * side - 1);
            if (offset >= center) offset++;
            augmented[i] = Shift(batch[i], size, offset % side - radius, offset / side - radius);
        }
        return augmented;
    }
}

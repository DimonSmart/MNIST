namespace Mnist.Core;

// A reporting-only perturbation; never used by locality training or selection.
public static class PixelTranslation
{
    public static Sample Shift(Sample sample, int side, int dx, int dy)
    {
        if (side < 1 || side > 28 || sample.Pixels.Length != side * side || Math.Abs((long)dx) >= side || Math.Abs((long)dy) >= side)
            throw new ArgumentException("Invalid translation dimensions.");
        var pixels = new float[side * side];
        var input = sample.Pixels.Span;
        for (int y = Math.Max(0, dy); y < Math.Min(side, side + dy); y++)
            for (int x = Math.Max(0, dx); x < Math.Min(side, side + dx); x++)
                pixels[y * side + x] = input[(y - dy) * side + x - dx];
        return new Sample(pixels, sample.Label);
    }
}

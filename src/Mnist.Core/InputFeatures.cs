namespace Mnist.Core;

public enum InputFeatureMode { Raw, Center, Deskew, Hog, DeskewHog }

// Image-only deterministic transforms: no learned parameters, labels or data-set statistics.
public static class InputFeatures
{
    public static void Validate(int resolution, InputFeatureMode mode)
    {
        if (!Enum.IsDefined(mode) || resolution < 1 || resolution > 28)
            throw new ArgumentException("Invalid feature configuration.");
        if (mode is InputFeatureMode.Hog or InputFeatureMode.DeskewHog && resolution != 14)
            throw new ArgumentException("HOG encodes 7 x 7 cells x 4 bins (196 inputs): use --resolution 14.");
    }

    public static float[] Extract(ReadOnlySpan<byte> pixels, int rows, int columns, int resolution, InputFeatureMode mode)
    {
        Validate(resolution, mode);
        if (rows < resolution || columns < resolution || pixels.Length != rows * columns)
            throw new ArgumentException("Invalid image dimensions.");
        if (mode is InputFeatureMode.Hog or InputFeatureMode.DeskewHog && (rows != 28 || columns != 28))
            throw new ArgumentException("HOG requires original 28 x 28 images.");
        var normalized = new float[pixels.Length];
        for (int i = 0; i < pixels.Length; i++) normalized[i] = pixels[i] / 255f;
        if (mode is InputFeatureMode.Center or InputFeatureMode.Deskew or InputFeatureMode.DeskewHog)
            normalized = Center(normalized, rows, columns, mode != InputFeatureMode.Center);
        if (mode is InputFeatureMode.Hog or InputFeatureMode.DeskewHog)
            return Hog(normalized);
        return Pool(normalized, rows, columns, resolution);
    }

    private static float[] Center(float[] pixels, int rows, int columns, bool deskew)
    {
        double mass = 0, mx = 0, my = 0;
        for (int y = 0; y < rows; y++)
            for (int x = 0; x < columns; x++)
            {
                double v = pixels[y * columns + x];
                mass += v;
                mx += v * x;
                my += v * y;
            }
        if (mass <= 1e-8) return pixels;
        mx /= mass; my /= mass;
        double xy = 0, yy = 0;
        if (deskew)
            for (int y = 0; y < rows; y++)
                for (int x = 0; x < columns; x++)
                {
                    double v = pixels[y * columns + x];
                    xy += v * (x - mx) * (y - my);
                    yy += v * (y - my) * (y - my);
                }
        // Inverse mapping: translation to center of mass plus horizontal shear.
        // Guard nearly flat images; clip the shear to avoid amplifying degenerate moments.
        double shear = deskew && yy > 1e-8 ? Math.Clamp(xy / yy, -1.0, 1.0) : 0;
        var result = new float[pixels.Length];
        for (int y = 0; y < rows; y++)
            for (int x = 0; x < columns; x++)
            {
                double relativeY = y - (rows - 1) / 2.0;
                double fromX = x - (columns - 1) / 2.0 + mx + shear * relativeY;
                double fromY = relativeY + my;
                result[y * columns + x] = Bilinear(pixels, rows, columns, fromX, fromY);
            }
        return result;
    }

    private static float Bilinear(float[] image, int rows, int columns, double x, double y)
    {
        int x0 = (int)Math.Floor(x), y0 = (int)Math.Floor(y);
        float dx = (float)(x - x0), dy = (float)(y - y0);
        float At(int col, int row) => (uint)col < (uint)columns && (uint)row < (uint)rows
            ? image[row * columns + col] : 0;
        return (At(x0, y0) * (1 - dx) + At(x0 + 1, y0) * dx) * (1 - dy)
            + (At(x0, y0 + 1) * (1 - dx) + At(x0 + 1, y0 + 1) * dx) * dy;
    }

    private static float[] Pool(float[] image, int rows, int columns, int resolution)
    {
        var result = new float[resolution * resolution];
        for (int y = 0; y < resolution; y++)
            for (int x = 0; x < resolution; x++)
            {
                float sum = 0; int count = 0;
                for (int row = y * rows / resolution; row < (y + 1) * rows / resolution; row++)
                    for (int col = x * columns / resolution; col < (x + 1) * columns / resolution; col++)
                    {
                        sum += image[row * columns + col];
                        count++;
                    }
                result[y * resolution + x] = sum / count;
            }
        return result;
    }

    // Compact HOG: 7 x 7 non-overlapping 4x4 pixel cells, four unsigned orientation bins.
    // Bilinear voting over angle; L2 cell normalization. Empty cells stay exactly zero.
    private static float[] Hog(float[] image)
    {
        const int n = 28, bins = 4;
        var hist = new float[7 * 7 * bins];
        float At(int x, int y) => (uint)x < n && (uint)y < n ? image[y * n + x] : 0;
        for (int y = 0; y < n; y++)
            for (int x = 0; x < n; x++)
            {
                float gx = At(x + 1, y) - At(x - 1, y);
                float gy = At(x, y + 1) - At(x, y - 1);
                float mag = MathF.Sqrt(gx * gx + gy * gy);
                if (mag <= 1e-8f) continue;
                float angle = MathF.Atan2(gy, gx);
                if (angle < 0) angle += MathF.PI;
                float orientation = angle * bins / MathF.PI;
                int bin = (int)orientation;
                float frac = orientation - bin;
                int cell = ((y / 4) * 7 + x / 4) * bins;
                hist[cell + bin % bins] += mag * (1 - frac);
                hist[cell + (bin + 1) % bins] += mag * frac;
            }
        for (int cell = 0; cell < hist.Length; cell += bins)
        {
            float square = 0;
            for (int k = 0; k < bins; k++) square += hist[cell + k] * hist[cell + k];
            if (square <= 1e-12f) continue;
            float norm = MathF.Sqrt(square);
            for (int k = 0; k < bins; k++) hist[cell + k] /= norm;
        }
        return hist;
    }
}

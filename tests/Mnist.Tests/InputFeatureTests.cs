using Mnist.Core;
using Xunit;

namespace Mnist.Tests;

public sealed class InputFeatureTests
{
    [Theory]
    [InlineData(InputFeatureMode.Center)]
    [InlineData(InputFeatureMode.Deskew)]
    [InlineData(InputFeatureMode.Hog)]
    [InlineData(InputFeatureMode.DeskewHog)]
    public void BlankImageIsFiniteAndZero(InputFeatureMode mode)
    {
        float[] x = InputFeatures.Extract(new byte[784], 28, 28, 14, mode);
        Assert.Equal(196, x.Length);
        Assert.All(x, v => Assert.Equal(0f, v));
    }

    [Fact]
    public void CenterTranslationIsInvariantAwayFromBoundary()
    {
        byte[] First(int shift)
        {
            var a = new byte[784];
            for (int y = 8; y < 15; y++)
                for (int x = 7; x < 11; x++) a[y * 28 + x + shift] = 100;
            return a;
        }
        foreach (var mode in new[] { InputFeatureMode.Center, InputFeatureMode.Deskew, InputFeatureMode.DeskewHog })
            Assert.Equal(InputFeatures.Extract(First(0), 28, 28, 14, mode),
                         InputFeatures.Extract(First(6), 28, 28, 14, mode));
    }

    [Fact]
    public void DeskewReducesCrossMoment()
    {
        var a = new byte[784];
        for (int y = 8; y < 20; y++) a[y * 28 + y] = 255;
        float Cross(float[] x)
        {
            float total = 0;
            for (int row = 0; row < 28; row++)
                for (int col = 0; col < 28; col++)
                    total += x[row * 28 + col] * (row - 13.5f) * (col - 13.5f);
            return Math.Abs(total);
        }
        float center = Cross(InputFeatures.Extract(a, 28, 28, 28, InputFeatureMode.Center));
        float deskew = Cross(InputFeatures.Extract(a, 28, 28, 28, InputFeatureMode.Deskew));
        Assert.True(deskew < center * .01f);
    }

    [Fact]
    public void HogHasFiniteNormalizedCellsAndIsContrastInvariant()
    {
        var a = new byte[784];
        for (int y = 6; y < 20; y++)
            for (int x = 10; x < 18; x++) a[y * 28 + x] = 100;
        var b = a.Select(x => (byte)(2 * x)).ToArray();
        float[] x1 = InputFeatures.Extract(a, 28, 28, 14, InputFeatureMode.Hog);
        float[] x2 = InputFeatures.Extract(b, 28, 28, 14, InputFeatureMode.Hog);
        Assert.Contains(x1, v => v > 0);
        for (int i = 0; i < x1.Length; i++)
        {
            Assert.True(float.IsFinite(x1[i]));
            Assert.InRange(x1[i], 0, 1.00001f);
            Assert.InRange(Math.Abs(x1[i] - x2[i]), 0, 1e-5f);
        }
        for (int i = 0; i < x1.Length; i += 4)
        {
            float norm2 = x1.Skip(i).Take(4).Sum(v => v * v);
            if (norm2 != 0) Assert.InRange(norm2, .99999f, 1.00001f);
        }
        Assert.Throws<ArgumentException>(() => InputFeatures.Extract(a, 28, 28, 28, InputFeatureMode.Hog));
    }
}

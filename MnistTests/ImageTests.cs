using System;
using System.Diagnostics;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using Mnist;

namespace MnistTests
{
    

    [TestClass]
    public class ImageTests
    {
        [TestMethod]
        public void PixelAccessSpeedTest()
        {
            var pixels = new byte[28, 28];
            for (var y = 0; y < 28; y++)
                for (var x = 0; x < 28; x++)
                    pixels[y, x] = (byte) (y*28 + x);

            var image = new Image(pixels);

            MeasurePixelAccessSpeed(image, GetByteByIndexUnsafe);
            MeasurePixelAccessSpeed(image, GetByteByIndexSafe);

            var t1 = MeasurePixelAccessSpeed(image, GetByteByIndexUnsafe).Elapsed;
            var t2 = MeasurePixelAccessSpeed(image, GetByteByIndexSafe).Elapsed;
            Console.WriteLine("Time elapsed: {0}", t1);
            Console.WriteLine("Time elapsed: {0}", t2);
            Console.WriteLine("Difference: {0:P}", t2.Ticks/(float) t1.Ticks);
        }

        private static Stopwatch MeasurePixelAccessSpeed(Image image, GetByteByIndexUnsafeDelegate func)
        {
            var stopwatch = new Stopwatch();
            stopwatch.Start();
            for (var i = 0; i < 10000; i++)
                for (var j = 0; j < 28*28; j++)
                {
                    var pixel = func(image, j);
                }
            stopwatch.Stop();
            return stopwatch;
        }

        private static byte GetByteByIndexUnsafe(Image image, int j)
        {
            return image.GetByteByIndexUnsafe(j);
        }

        private static byte GetByteByIndexSafe(Image image, int j)
        {
            return image[j];
        }

        private delegate byte GetByteByIndexUnsafeDelegate(Image image, int j);
    }
}
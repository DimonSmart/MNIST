using System.Drawing;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using Mnist;
using Image = Mnist.Image;

namespace MnistGeneticAlgorithmTests
{
    [TestClass]
    public class ImageConverterTest
    {
        [TestMethod]
        public void ConvertToBitmap()
        {
            var pixels = new byte[2, 2];

            Assert.AreEqual(Color.FromArgb(0xFF, 0, 0, 0), new Image(pixels).MakeBitmap().GetPixel(0, 0));

            pixels[0, 0] = 0xFF;

            Assert.AreEqual(Color.FromArgb(0xFF, 0xFF, 0xFF, 0xFF), new Image(pixels).MakeBitmap().GetPixel(0, 0));
        }

        [TestMethod]
        public void ConvertFromBitmap()
        {
            var bytes = new byte[2, 2];

            var image = new Image(bytes).MakeBitmap().MakeImage();
            Assert.AreEqual(2, image.Width);
            Assert.AreEqual(2, image.Height);
            Assert.AreEqual(0, image.Pixels[0, 0]);
            Assert.AreEqual(0, image.Pixels[0, 1]);
            Assert.AreEqual(0, image.Pixels[1, 0]);
            Assert.AreEqual(0, image.Pixels[1, 1]);

            bytes[1, 0] = 0xFF;
            image = new Image(bytes).MakeBitmap().MakeImage();
            Assert.AreEqual(2, image.Width);
            Assert.AreEqual(2, image.Height);
            Assert.AreEqual(0, image.Pixels[0, 0]);
            Assert.AreEqual(0xFF, image.Pixels[0, 1]);
            Assert.AreEqual(0, image.Pixels[1, 0]);
            Assert.AreEqual(0, image.Pixels[1, 1]);
        }

        [TestMethod]
        public void ScaleImageTest()
        {
            var bytes = new byte[2, 2];
            bytes[0, 0] = 0xFF;
            var image = new Image(bytes);
            var scaledImage = image.ScaleTo(new Size(4, 4));

            Assert.AreEqual(4, scaledImage.Width);
            Assert.AreEqual(4, scaledImage.Height);
            Assert.AreEqual(0xFF, scaledImage.Pixels[0, 0]);
            //smoothed image after scale
            Assert.AreEqual(128, scaledImage.Pixels[0, 1]);
            Assert.AreEqual(128, scaledImage.Pixels[1, 0]);
            Assert.AreEqual(64, scaledImage.Pixels[1, 1]);
        }
    }
}
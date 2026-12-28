using System.Drawing;

namespace Mnist
{
    public static class ImageExtension
    {
        public static Bitmap MakeBitmap(this Image image, bool invert = false)
        {
            var bitmap = new Bitmap(image.Width, image.Height);

            for (var y = 0; y < image.Height; ++y)
            {
                for (var x = 0; x < image.Width; ++x)
                {
                    var pixelColor = invert ? 255 - image[y, x] : image[y, x];
                    bitmap.SetPixel(x, y, Color.FromArgb(pixelColor, pixelColor, pixelColor));
                }
            }
            return bitmap;
        }

        public static Image MakeImage(this Bitmap bitmap)
        {
            var bytes = new byte[bitmap.Width, bitmap.Height];

            for (var y = 0; y < bitmap.Height; ++y)
            {
                for (var x = 0; x < bitmap.Width; ++x)
                {
                    bytes[x, y] = bitmap.GetPixel(x, y).R;
                }
            }

            return new Image(bytes);
        }

        public static Image ScaleTo(this Image image, Size newSize)
        {
            var bitmap = image.MakeBitmap();
            var scaledBitmap = new Bitmap(bitmap, newSize);
            return MakeImage(scaledBitmap);
        }
    }
}
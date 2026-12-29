using System.Text;

namespace Mnist
{
    public class Image
    {
        public readonly int Height;
        public readonly byte[,] Pixels;
        public readonly int Width;


        public Image() : this(new byte[28, 28])
        {
        }

        public Image(byte[,] pixels)
        {
            Pixels = pixels;
            Width = pixels.GetLength(0);
            Height = pixels.GetLength(1);
        }


        public byte this[int index]
        {
            get
            {
                var x = index%Width;
                var y = index/Width;
                return Pixels[x, y];
            }
        }

        public byte this[int x, int y] => Pixels[x, y];

        public byte GetByteByIndexUnsafe(int index)
        {
            unsafe
            {
                fixed (byte* dataPtr = Pixels)
                {
                    return dataPtr[index];
                }
            }
        }

        public override string ToString()
        {
            var sb = new StringBuilder();
            for (var i = 0; i < Height; i++)
            {
                for (var j = 0; j < Width; j++)
                    if (Pixels[i, j] == 0)
                        sb.Append("   ");
                    else
                        sb.Append(Pixels[i, j].ToString("X2") + " ");
                sb.AppendLine();
            }
            return sb.ToString();
        }
    }
}
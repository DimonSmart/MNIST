namespace Mnist
{
    public class MnistImage : Image
    {
        public byte Label;

        public MnistImage(byte[,] pixels, byte label) : base(pixels)
        {
            Label = label;
        }

        public override string ToString()
        {
            return string.Format($"Number: {Label}") + base.ToString();
        }
    }
}
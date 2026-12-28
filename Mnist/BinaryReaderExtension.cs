using System;
using System.IO;

namespace Mnist
{
    public static class BinaryReaderExtension
    {
        public static int ReadInt32Reversed(this BinaryReader binaryReader)
        {
            return ReverseBytes(binaryReader.ReadInt32());
        }

        public static int ReverseBytes(int v)
        {
            var intAsBytes = BitConverter.GetBytes(v);
            Array.Reverse(intAsBytes);
            return BitConverter.ToInt32(intAsBytes, 0);
        }
    }
}
using System;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;

namespace Mnist
{
    public static class MnistDataLoader
    {
        public static IEnumerable<MnistImage> LoadData(string pixelFile, string labelFile)
        {
            var result = new List<MnistImage>();
            using (var ifsPixels = GetMemoryStream(pixelFile))
            {
                using (var ifsLabels = GetMemoryStream(labelFile))
                {
                    using (var brImages = new BinaryReader(ifsPixels))
                    {
                        using (var brLabels = new BinaryReader(ifsLabels))
                        {
                            if (brImages.ReadInt32Reversed() != 2051)
                                throw new Exception("Invalid magic byte for images file");

                            var imageCount = brImages.ReadInt32Reversed();
                            var numRows = brImages.ReadInt32Reversed();
                            var numCols = brImages.ReadInt32Reversed();

                            if (brLabels.ReadInt32Reversed() != 2049)
                                throw new Exception("Invalid magic byte for image description file");

                            var numLabels = brLabels.ReadInt32Reversed();
                            if (numLabels != imageCount)
                                throw new Exception("Number of images must be equal to number of labels");

                            for (var di = 0; di < imageCount; di++)
                            {
                                var pixels = new byte[numRows, numCols];
                                for (var i = 0; i < 28; i++)
                                    for (var j = 0; j < 28; j++)
                                        pixels[i, j] = brImages.ReadByte();

                                var label = brLabels.ReadByte();
                                var img = new MnistImage(pixels, label);
                                result.Add(img);
                            }
                        }
                    }
                }
            }
            return result;
        }

        private static MemoryStream GetMemoryStream(string inputFileName)
        {
            MemoryStream ms;
            using (var originalFileStream = new FileStream(inputFileName, FileMode.Open))
            {
                using (var decompressionStream = new GZipStream(originalFileStream, CompressionMode.Decompress))
                {
                    ms = new MemoryStream();
                    decompressionStream.CopyTo(ms);
                }
            }
            ms.Seek(0, SeekOrigin.Begin);
            return ms;
        }


        /// <summary>
        ///     train-labels.idx1-ubyte, train-labels.idx1-ubyte.gzip
        /// </summary>
        /// <param name="inputFileName"></param>
        /// <param name="outputFileName"></param>
        public static void MakeGzippedFile(string inputFileName, string outputFileName)
        {
            using (var originalFileStream = new FileStream(inputFileName, FileMode.Open))
            {
                using (var outputfileStream = File.Create(outputFileName))
                {
                    using (var compressedStream = new GZipStream(outputfileStream, CompressionMode.Compress))
                    {
                        originalFileStream.CopyTo(compressedStream);
                    }
                }
            }
        }
    }
}
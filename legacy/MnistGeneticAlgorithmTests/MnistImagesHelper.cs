using System.Linq;
using Mnist;

namespace MnistGeneticAlgorithmTests
{
    public static class MnistImagesHelper
    {
        public static MnistImage[] Images = MnistDataLoader.LoadData("train-images.idx3-ubyte.gzip", "train-labels.idx1-ubyte.gzip").ToArray();
    }
}
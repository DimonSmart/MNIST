using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using Mnist;
using NeuralNetwork;

namespace NeuralNetworkTests
{
    [TestClass]
    public class MnistNeuralNetworkTests
    {
        private readonly IEnumerable<MnistImage> _numberImages;


        public MnistNeuralNetworkTests()
        {
            _numberImages =
                MnistDataLoader.LoadData("train-images.idx3-ubyte.gzip", "train-labels.idx1-ubyte.gzip").Take(1000);
        }

        [TestMethod]
        public void MnistNeuralNetworkInitializationFromScratchTest()
        {
            var nn = new MnistNeuralNetwork(1000);

            foreach (var image in _numberImages)
            {
                nn.SetImage(image);
                nn.Do(5);
                Debug.WriteLine(nn.GetResult());
            }
        }
    }
}
using System.Diagnostics;
using System.Linq;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using Mnist;

namespace MnistTests
{
    [TestClass]
    public class MnistDataLoaderTests
    {
        [TestMethod]
        public void LoadDataTest()
        {
            var numbers =
                MnistDataLoader.LoadData("train-images.idx3-ubyte.gzip", "train-labels.idx1-ubyte.gzip").Take(100);
            foreach (var number in numbers)
            {
                Debug.WriteLine(number.ToString());
            }
        }
    }
}
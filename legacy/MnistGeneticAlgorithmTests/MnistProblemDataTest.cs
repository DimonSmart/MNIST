using System.Linq;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using MnistGeneticAlgorithm;

namespace MnistGeneticAlgorithmTests
{
    [TestClass]
    public class MnistProblemDataTest
    {
        [TestMethod]
        public void MnistProblemDataConstructor()
        {
            var problemData = new MnistProblemData(MnistImagesHelper.Images, new MnistProblemSettings());
            Assert.IsNotNull(problemData);
        }
    }
}
using System.Diagnostics;
using GeneticAlgorithm;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using MnistGeneticAlgorithm;

namespace MnistGeneticAlgorithmTests
{
    [TestClass]
    public class MnistGeneticAlgorithmTest
    {
        [TestMethod]
        public void MnistFitnessFuncTest()
        {
            var mnistProblemData = new MnistProblemData(MnistImagesHelper.Images, 
                new MnistProblemSettings
                {
                    TrainForNumber = 0,
                    ChromosomeLength = 100,
                    NeuralNetworkIterations = 5,
                    PositiveImages = 10,
                    NegativeImages = 10
                });

            var geneticAlgorihtmSettings = new GeneticAlgorithmSettings
            {
                Population = 50
            };


            var mnistGenetic = new MnistGenetic(mnistProblemData);

            mnistGenetic.Initialize();
            for (var i = 0; i < 5; i++)
            {
                mnistGenetic.Solve(5);
                Debug.WriteLine(mnistGenetic.GetBestResult());
            }
        }
    }
}
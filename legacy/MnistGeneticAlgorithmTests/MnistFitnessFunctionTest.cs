using System.Collections.Generic;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using MnistGeneticAlgorithm;
using MnistGeneticAlgorithm.NeuralNetwork;

namespace MnistGeneticAlgorithmTests
{
    [TestClass]
    public class MnistFitnessFunctionTest
    {
        [TestMethod]
        public void MinstFitnessInstantiation()
        {
            var problemData = new MnistProblemData(MnistImagesHelper.Images, new MnistProblemSettings());
            var fitness = new MnistFitness(problemData);
        }

        [TestMethod]
        public void MinstFitnessGetScore()
        {
            var problemData = new MnistProblemData(MnistImagesHelper.Images, new MnistProblemSettings
            {
                ChromosomeLength = 10
            });

            var fitness = new MnistFitness(problemData);

            var mnistChromosome = new MnistChromosome(new List<MnistGen>
            {
                new MnistGen(new[] {new Link(0,0.0)}, typeof(MinNeuron)),
                new MnistGen(new[] {new Link(1,0.0)}, typeof(MinNeuron))
            });

            fitness.GetScore(mnistChromosome);
        }
    }
}
using System.Collections.Generic;
using System.Drawing;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using TsmGeneticAlgorihm;
using NeuronValue = System.Int32;

namespace TsmTests
{
    [TestClass]
    public class TsmFitnessUnitTests
    {
        [TestMethod]
        public void FitnessTestOnTwoPointsPath()
        {
            var points = new List<Point> {new Point(0, 0), new Point(3, 4)};
            var fitness = new TsmFitness(new TsmProblemData(points));
            var chromosome = new TsmChromosome(new List<int> {0, 1});

            Assert.AreEqual(5, fitness.GetScore(chromosome));
        }

        [TestMethod]
        public void FitnessTestOnThreePointsPath()
        {
            var points = new List<Point> {new Point(0, 0), new Point(3, 4), new Point(3, 0)};
            var fitness = new TsmFitness(new TsmProblemData(points));
            Assert.AreEqual(9, fitness.GetScore(new TsmChromosome(new List<int> {0, 1, 2})));
            Assert.AreEqual(7, fitness.GetScore(new TsmChromosome(new List<int> {1, 2, 0})));
            Assert.AreEqual(9, fitness.GetScore(new TsmChromosome(new List<int> {2, 1, 0})));
        }
    }
}
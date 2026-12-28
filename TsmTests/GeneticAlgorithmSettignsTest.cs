using System.Diagnostics;
using GeneticAlgorithm;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace TsmTests
{
    [TestClass]
    public class GeneticAlgorithmSettignsTest
    {
        [TestMethod]
        public void RangesTest()
        {
            const int size = 100;
            const int bestChromosomes = 20;
            const int newChromosomes = 10;
            const int mutationChromosomes = 10;

            var settings = new GeneticAlgorithmSettings(size, bestChromosomes, newChromosomes, mutationChromosomes);
            Debug.WriteLine(settings);


            Assert.AreEqual(size, settings.Population);

            Assert.AreEqual(0, settings.PopulationRange.From);
            Assert.AreEqual(size, settings.PopulationRange.To);

            Assert.AreEqual(size - newChromosomes, settings.NewChromosomesRange.From);
            Assert.AreEqual(size, settings.NewChromosomesRange.To);

            Assert.AreEqual(size - newChromosomes - mutationChromosomes, settings.MutationChromosomesRange.From);
            Assert.AreEqual(size - newChromosomes, settings.MutationChromosomesRange.To);
        }
    }
}
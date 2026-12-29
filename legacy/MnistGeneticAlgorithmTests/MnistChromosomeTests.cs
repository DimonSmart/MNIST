using System.Collections.Generic;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using MnistGeneticAlgorithm;
using MnistGeneticAlgorithm.NeuralNetwork;

namespace MnistGeneticAlgorithmTests
{
    [TestClass]
    public class MnistChromosomeTest
    {
        [TestMethod]
        public void MnistChromosomeCrossoverTest()
        {
            var a = new MnistChromosome(new List<MnistGen>
            {
                new MnistGen(new[] {new Link(0,0.0)}, typeof(MinNeuron)),
                new MnistGen(new[] {new Link(1,0.0), }, typeof(MinNeuron))
            });

            var b = new MnistChromosome(new List<MnistGen>
            {
                new MnistGen(new[] {new Link(0,0.0)}, typeof(MaxNeuron)),
                new MnistGen(new[] {new Link(2,0.0)}, typeof(MaxNeuron))
            });

            var c = a.Crossover(b);

            Assert.AreEqual(2, c.Length);
            Assert.AreEqual(typeof(MinNeuron), c[0].NeuronType);
            Assert.AreEqual(1, c[0].Inputs.Length);
            Assert.AreEqual(0, c[0].Inputs[0].Input);

            Assert.AreEqual(typeof(MaxNeuron), c[1].NeuronType);
            Assert.AreEqual(1, c[1].Inputs.Length);
            Assert.AreEqual(2, c[1].Inputs[0].Input);
        }
    }
}
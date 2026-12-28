using System;
using Common;
using GeneticAlgorithm;
using MnistGeneticAlgorithm.NeuralNetwork;

namespace MnistGeneticAlgorithm
{
    public class MnistGenetic : Genetic<MnistChromosome>
    {
        private readonly MnistProblemData _mnistProblemData;
        private Random _random = new Random();

        public MnistGenetic(MnistProblemData mnistProblemData)
            : base(mnistProblemData.ProblemSettings.GeneticSettings)
        {
            _mnistProblemData = mnistProblemData;
        }

        protected override IFitness<MnistChromosome> GetFitness()
        {
            return new MnistFitness(_mnistProblemData);
        }

        protected override MnistChromosome GetNewChromosome()
        {
            var gens = new MnistGen[_mnistProblemData.ProblemSettings.ChromosomeLength];
            for (var i = 0; i < gens.Length; i++)
            {
                var links = new Link[Rnd.Next(2, 5)];
                for (var index = 0; index < links.Length; index++)
                {
                    var imageLength = _mnistProblemData.ImageSize.Width*_mnistProblemData.ImageSize.Height;
                    var to = imageLength + i;
                    var from = to - imageLength < 0 ? 0 : to - imageLength;
                    links[index] =  new Link(_random.Next(from, to), _random.NextDouble());
                }

                var neuronType = Neurons.GetRandomNeuronType();
                gens[i] = new MnistGen(links, neuronType);
            }
            return new MnistChromosome(gens);
        }
    }
}
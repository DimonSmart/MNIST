using System;
using System.Collections.Generic;
using System.Linq;
using Common;
using GeneticAlgorithm;
using MnistGeneticAlgorithm.NeuralNetwork;

namespace MnistGeneticAlgorithm
{
    public sealed class MnistChromosome : IChromosome<MnistChromosome>
    {
        private readonly Random _random = new Random();

        private static readonly MutationType[] Mutations =
            Enum.GetValues(typeof(MutationType)).OfType<MutationType>().ToArray();

        private readonly MnistGen[] _gens;

        public MnistChromosome(IEnumerable<MnistGen> gens)
        {
            _gens = gens.ToArray();
        }

        public MnistGen this[int key]
        {
            get { return _gens[key]; }
            set { _gens[key] = value; }
        }

        public int Length => _gens.Length;

        public MnistChromosome Mutate()
        {
            var newChromosome = new MnistChromosome(_gens);

            switch (Mutations[Rnd.Next(Mutations.Length)])
            {
                case MutationType.RandomWeight:
                {
                        var gen = Rnd.Next(newChromosome.Length);
                    newChromosome[gen].Inputs[Rnd.Next(newChromosome[gen].Inputs.Length)].Weight = _random.NextDouble();
                    break;
                }

                case MutationType.SwapGenInputs:
                {
                    var fromGen = Rnd.Next(newChromosome.Length);
                    var toGen = Rnd.Next(newChromosome.Length);
                    newChromosome[toGen].Inputs[Rnd.Next(newChromosome[toGen].Inputs.Length)] =
                        newChromosome[fromGen].Inputs[Rnd.Next(newChromosome[fromGen].Inputs.Length)];
                    break;
                }

                case MutationType.RandomGenType:
                {
                    newChromosome[Rnd.Next(_gens.Length)].NeuronType = Neurons.GetRandomNeuronType();
                    break;
                }

                case MutationType.AddRandomInput:
                {
                    var gen = Rnd.Next(newChromosome.Length);
                    var inputs = newChromosome[gen].Inputs;
                    var fromGen = Rnd.Next(newChromosome.Length);
                    var newInput = newChromosome[fromGen].Inputs[Rnd.Next(newChromosome[fromGen].Inputs.Length)];
                    Array.Resize(ref inputs, inputs.Length + 1);
                    inputs[inputs.Length - 1] = newInput;
                    newChromosome[gen] = new MnistGen(inputs, newChromosome[gen].NeuronType);
                    break;
                }

                case MutationType.RemoveRandomInput:
                    {
                        var gen = Rnd.Next(newChromosome.Length);
                        var inputs = newChromosome[gen].Inputs;
                        if (inputs.Length == 1)
                        {
                            break;
                        }
                        var newInputs = inputs.ToList();
                        newInputs.RemoveAt(Rnd.Next(inputs.Length));
                        newChromosome[gen] = new MnistGen(newInputs.ToArray(), newChromosome[gen].NeuronType);
                        break;
                    }

                default:
                    throw new ArgumentOutOfRangeException();
            }
            return newChromosome;
        }

        public MnistChromosome Crossover(MnistChromosome source)
        {
            var crosspoint = Rnd.Next(1, Length - 1);
            var gens = new MnistGen[Length];
            for (var i = 0; i < crosspoint; i++)
            {
                gens[i] = _gens[i];
            }

            for (var i = crosspoint; i < source.Length; i++)
            {
                gens[i] = source[i];
            }

            return new MnistChromosome(gens);
        }


        public override string ToString()
        {
            return string.Join(",", _gens.Take(1).Select(g => g.ToString()));
        }

        private enum MutationType
        {
            SwapGenInputs,
            RandomGenType,
            AddRandomInput,
            RemoveRandomInput,
            RandomWeight
        }
    }
}
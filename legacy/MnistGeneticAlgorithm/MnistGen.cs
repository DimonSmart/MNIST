using System;
using MnistGeneticAlgorithm.NeuralNetwork;

namespace MnistGeneticAlgorithm
{


    public class MnistGen
    {
        public readonly Link[] Inputs;
        public Type NeuronType;

        public MnistGen(Link[] inputs, Type neuronType)
        {
            Inputs = inputs;
            NeuronType = neuronType;
        }

        public override string ToString()
        {
            return $"Type:{NeuronType.UnderlyingSystemType.Name}" + ", " + string.Join(",", Inputs);
        }
    }
}
using System;
using System.Linq;

namespace MnistGeneticAlgorithm.NeuralNetwork
{
    using NeuronValue = Int32;

    // ReSharper disable once BuiltInTypeReferenceStyle
    public class MinusMinNeuron : NeuronBase<NeuronValue>

    {
        public MinusMinNeuron(INeuralNetworkData<int> neurons, Link[] inputs) : base(neurons, inputs)
        {
        }

        public override int CalculateValue()
        {
            return -(int) Inputs.Select(i => Neurons.GetValue(i.Input)*i.Weight).Min();
        }

        protected override int CalculateValueRecursive()
        {
            return -(int) Inputs.Select(i => Neurons.GetValueRecursive(i.Input)*i.Weight).Min();
        }
    }
}
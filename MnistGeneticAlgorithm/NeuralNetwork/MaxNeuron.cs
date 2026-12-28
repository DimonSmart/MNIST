using System;
using System.Linq;

namespace MnistGeneticAlgorithm.NeuralNetwork
{
    using NeuronValue = Int32;

    // ReSharper disable once BuiltInTypeReferenceStyle
    public class MaxNeuron : NeuronBase<NeuronValue>

    {
        public MaxNeuron(INeuralNetworkData<int> neurons, Link[] inputs) : base(neurons, inputs)
        {
        }

        public override NeuronValue CalculateValue()
        {
            return (NeuronValue) Inputs.Select(i => Neurons.GetValue(i.Input)*i.Weight).Max();
        }

        protected override int CalculateValueRecursive()
        {
            return (int) Inputs.Select(i => Neurons.GetValueRecursive(i.Input)*i.Weight).Max();
        }
    }
}
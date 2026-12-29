using System;
using System.Linq;

namespace MnistGeneticAlgorithm.NeuralNetwork
{
    using NeuronValue = Int32;

    // ReSharper disable once BuiltInTypeReferenceStyle
    public class MinNeuron : NeuronBase<NeuronValue>

    {
        public MinNeuron(INeuralNetworkData<int> neurons, Link[] inputs) : base(neurons, inputs)
        {
        }

        public override NeuronValue CalculateValue()
        {
            return (NeuronValue) Inputs.Select(i => Neurons.GetValue(i.Input)*i.Weight).Min();
        }

        protected override NeuronValue CalculateValueRecursive()
        {
            return (NeuronValue) Inputs.Select(i => Neurons.GetValueRecursive(i.Input)*i.Weight).Min();
        }
    }
}
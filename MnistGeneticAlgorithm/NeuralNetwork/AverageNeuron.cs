using System;
using System.Linq;

namespace MnistGeneticAlgorithm.NeuralNetwork
{
    using NeuronValue = Int32;

    // ReSharper disable once BuiltInTypeReferenceStyle
    public class AverageNeuron : NeuronBase<NeuronValue>

    {
        public AverageNeuron(INeuralNetworkData<int> neurons, Link[] inputs) : base(neurons, inputs)
        {
        }


        public override NeuronValue CalculateValue()
        {
            return (NeuronValue) Inputs.Select(i => Neurons.GetValue(i.Input)*i.Weight).Average();
        }


        protected override NeuronValue CalculateValueRecursive()
        {
            return (NeuronValue) Inputs.Select(i => Neurons.GetValueRecursive(i.Input)*i.Weight).Average();
        }
    }
}
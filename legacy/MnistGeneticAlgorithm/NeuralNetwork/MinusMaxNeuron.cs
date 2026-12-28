using System;
using System.Linq;

namespace MnistGeneticAlgorithm.NeuralNetwork
{
    using NeuronValue = Int32;

    // ReSharper disable once BuiltInTypeReferenceStyle
    public class MinusMaxNeuron : NeuronBase<NeuronValue>

    {
        public MinusMaxNeuron(INeuralNetworkData<NeuronValue> neurons, Link[] inputs) : base(neurons, inputs)
        {
        }

        public override NeuronValue CalculateValue()
        {
            return  -(NeuronValue)Inputs.Select(i => Neurons.GetValue(i.Input)*i.Weight).Max();
        }

        protected override NeuronValue CalculateValueRecursive()
        {
            return -(NeuronValue)Inputs.Select(i => Neurons.GetValueRecursive(i.Input)*i.Weight).Max();
        }
    }
}
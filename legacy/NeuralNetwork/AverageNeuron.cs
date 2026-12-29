using System;
using System.Linq;

namespace NeuralNetwork
{
    using NeuronValue = Int32;

    public class AverageNeuron : NeuronBase<NeuronValue>

    {
        public AverageNeuron(INeuralNetworkData<NeuronValue> neurons, Int32[] inputs) : base(neurons, inputs)
        {
        }

        public override void Calculate()
        {
            NextValue = (NeuronValue) Inputs.Select(i => Neurons.GetValue(i)).Average();
        }
    }
}
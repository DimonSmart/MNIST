using System.Linq;

namespace NeuralNetwork
{
    public class MaxNeuron : NeuronBase<int>

    {
        public MaxNeuron(INeuralNetworkData<int> neurons, int[] inputs) : base(neurons, inputs)
        {
        }

        public override void Calculate()
        {
            NextValue = Inputs.Select(i => Neurons.GetValue(i)).Max();
        }
    }
}
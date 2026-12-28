using System.Linq;

namespace NeuralNetwork
{
    public class MinNeuron : NeuronBase<int>

    {
        public MinNeuron(INeuralNetworkData<int> neurons, int[] inputs) : base(neurons, inputs)
        {
        }

        public override void Calculate()
        {
            NextValue = Inputs.Select(i => Neurons.GetValue(i)).Min();
        }
    }
}
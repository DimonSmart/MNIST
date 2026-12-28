using System;

namespace MnistGeneticAlgorithm
{
    [Serializable]
    public class MnistGenDto
    {
        public Link[] Inputs;
        public string NeuronType;

        public MnistGenDto()
        {
        }

        public MnistGenDto(MnistGen gen)
        {
            Inputs = (Link[]) gen.Inputs.Clone();
            NeuronType = gen.NeuronType.FullName;
        }
    }
}
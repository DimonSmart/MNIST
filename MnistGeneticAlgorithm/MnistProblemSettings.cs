using System.Runtime.Serialization;
using GeneticAlgorithm;

namespace MnistGeneticAlgorithm
{
    [DataContract]
    [KnownType(typeof(MnistProblemData))]
    public class MnistProblemSettings
    {
        [DataMember] public int ChromosomeLength = 1000;

        [DataMember] public GeneticAlgorithmSettings GeneticSettings = new GeneticAlgorithmSettings();

        [DataMember] public int NegativeImages;

        [DataMember] public int NeuralNetworkIterations = 10;

        [DataMember] public Penalties Penalty = new Penalties();

        [DataMember] public int PositiveImages;

        [DataMember] public int TrainForNumber;
    }
}
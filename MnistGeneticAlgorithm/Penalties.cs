using System.Runtime.Serialization;

namespace MnistGeneticAlgorithm
{
    [DataContract]
    public class Penalties
    {
        [DataMember]
        public int FalseNegativePenalty = 10;
        [DataMember]
        public int FalsePositivePenalty = 5;
        [DataMember]
        public int TrueNegativePenalty = 0;
        [DataMember]
        public int TruePositivePenalty = 0;
    }
}
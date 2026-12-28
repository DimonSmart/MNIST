using System.Runtime.Serialization;
using System.Text;
using Newtonsoft.Json;
using Newtonsoft.Json.Converters;

namespace GeneticAlgorithm
{
    [DataContract]
    [KnownType(typeof(ScoreStrategy))]
    public class GeneticAlgorithmSettings
    {
        public enum ScoreStrategy
        {
            Parallel,
            Sequental
        }

        [DataMember]
        [JsonConverter(typeof(StringEnumConverter))]

        public ScoreStrategy Strategy { get; set; } = ScoreStrategy.Parallel;

        [DataMember]
        public int BestChromosomes;

        /// <summary>
        ///     Chromosomes generated with crossover function on each iteration
        ///     0 ... (Population - KeepGens - NewGens)
        /// </summary>
        /// 
        [DataMember]
        public int CrossoverChromosomes;

        [DataMember]
        public int MutationChromosomes;

        /// <summary>
        ///     New chromosomes added every iteration
        /// </summary>
        [DataMember]
        public readonly int NewChromosomes;

        /// <summary>
        ///     Total chromosomes quantity
        /// </summary>
        [DataMember]
        public int Population;

        public GeneticAlgorithmSettings(int population = 100, int bestChromosomes = 10, int newChromosomes = 10, int mutationChromosomes = 20)
        {
            Population = population;
            BestChromosomes = bestChromosomes;
            NewChromosomes = newChromosomes;
            MutationChromosomes = mutationChromosomes;
        }

        public Range PopulationRange => new Range(0, Population);
        public Range NewChromosomesRange => new Range(Population - NewChromosomes, Population);
        public Range MutationChromosomesRange => NewChromosomesRange - MutationChromosomes;

        // NB! Update in case of add remove specialized range
        public Range BodyRange => new Range(BestChromosomes, MutationChromosomesRange.From);


        public override string ToString()
        {
            var sb = new StringBuilder();
            sb.AppendLine($"Population: {Population}");
            sb.AppendLine($"PopulationRange: {PopulationRange}");
            sb.AppendLine($"NewChromosomes: {NewChromosomes}");
            sb.AppendLine($"NewChromosomesRange: {NewChromosomesRange}");
            sb.AppendLine($"MutationChromosomes: {MutationChromosomes}");
            sb.AppendLine($"MutationChromosomesRange: {MutationChromosomesRange}");
            return sb.ToString();
        }
    }
}
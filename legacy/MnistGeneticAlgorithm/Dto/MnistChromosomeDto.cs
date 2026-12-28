using System;

namespace MnistGeneticAlgorithm
{
    [Serializable]
    public class MnistChromosomeDto
    {
        public MnistGenDto[] Gens;

        public MnistChromosomeDto()
        {
        }

        public MnistChromosomeDto(MnistChromosome chromosome)
        {
            Gens = new MnistGenDto[chromosome.Length];
            for (var i = 0; i < chromosome.Length; i++)
                Gens[i] = new MnistGenDto(chromosome[i]);
        }
    }
}
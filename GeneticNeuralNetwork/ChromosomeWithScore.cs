using System.CodeDom;
using System.Diagnostics;
using System.Linq;

namespace GeneticAlgorithm
{
    [DebuggerDisplay("Score = {Score}")]

    public class ChromosomeWithScore<T>
    {
        public T Chromosome;
        public int Score;

        public override string ToString()
        {
            return $"Score: {Score}, Chromosome: {Chromosome}";
        }
    }
}
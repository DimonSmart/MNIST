using System;
using System.Collections.Generic;
using System.Linq;
using GeneticAlgorithm;

namespace TsmGeneticAlgorihm
{
    /// <summary>
    ///     Represent sequence of numbers
    /// </summary>
    public sealed class TsmChromosome : IChromosome<TsmChromosome>
    {
        private static readonly Random Rnd = new Random();
        private readonly int[] _positions;

        public TsmChromosome(IEnumerable<int> points)
        {
            _positions = points.ToArray();
        }

        public int this[int key]
        {
            get { return _positions[key]; }
            set { _positions[key] = value; }
        }

        public int Length => _positions.Length;

        public TsmChromosome Crossover(TsmChromosome source)
        {
            throw new NotImplementedException();
        }

        TsmChromosome IChromosome<TsmChromosome>.Mutate()
        {
            var newChromosome = new TsmChromosome(_positions);
            var a = Rnd.Next(_positions.Length);
            var b = Rnd.Next(_positions.Length);
            var temp = newChromosome._positions[a];
            newChromosome._positions[a] = newChromosome._positions[b];
            newChromosome._positions[b] = temp;
            return newChromosome;
        }

        public override string ToString()
        {
            return string.Join(",", _positions);
        }
    }
}
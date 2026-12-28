using System;
using GeneticAlgorithm;

namespace TsmGeneticAlgorihm
{
    public class TsmFitness : IFitness<TsmChromosome>
    {
        private readonly TsmProblemData _tsmProblemData;

        public TsmFitness(TsmProblemData tsmProblemData)
        {
            _tsmProblemData = tsmProblemData;
        }

        public int GetScore(TsmChromosome chromosome)
        {
            var length = 0.0;
            for (var i = 0; i < _tsmProblemData.Points.Length - 1; i++)
            {
                double a = _tsmProblemData.Points[chromosome[i + 1]].X - _tsmProblemData.Points[chromosome[i]].X;
                double b = _tsmProblemData.Points[chromosome[i + 1]].Y - _tsmProblemData.Points[chromosome[i]].Y;
                length += Math.Sqrt(a*a + b*b);
            }

            return (int) length;
        }
    }
}
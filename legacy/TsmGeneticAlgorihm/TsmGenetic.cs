using System;
using System.Collections.Generic;
using System.Drawing;
using System.Text;
using Common;
using GeneticAlgorithm;

namespace TsmGeneticAlgorihm
{
    public class TsmGenetic : Genetic<TsmChromosome>
    {
        private readonly TsmProblemData _tsmProblemData;

        public TsmGenetic(GeneticAlgorithmSettings geneticAlgorithmSettings, IEnumerable<Point> points)
            : base(geneticAlgorithmSettings)
        {
            _tsmProblemData = new TsmProblemData(points);
        }

        public int Length => _tsmProblemData.Points.Length;

        protected override TsmChromosome GetNewChromosome()
        {
            var positions = new int[Length];
            for (var i = 0; i < positions.Length; i++)
            {
                positions[i] = i;
            }

            Array.Sort(positions, (i, i1) => Rnd.Next(-1, 2));
            return new TsmChromosome(positions);
        }

        protected override IFitness<TsmChromosome> GetFitness()
        {
            return new TsmFitness(_tsmProblemData);
        }

        public override string ToString()
        {
            var sb = new StringBuilder();
            sb.AppendLine("Points");
            sb.AppendLine(_tsmProblemData.ToString());
            sb.AppendLine(base.ToString());
            return sb.ToString();
        }
    }
}
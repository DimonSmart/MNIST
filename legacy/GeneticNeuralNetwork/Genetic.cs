using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace GeneticAlgorithm
{
    public abstract class Genetic<T> where T : IChromosome<T>
    {
        public enum FitnesDirection
        {
            HigherIsBetter,
            LowerIsBetter
        }

        private readonly ChromosomeWithScore<T>[] _chromosomes;

        private readonly Random _random = new Random();

        private readonly GeneticAlgorithmSettings _settings;

        private IFitness<T> _fitness;

        protected Genetic(GeneticAlgorithmSettings geneticAlgorithmSettings)
        {
            _settings = geneticAlgorithmSettings;
            _chromosomes = new ChromosomeWithScore<T>[_settings.Population];
        }


        public FitnesDirection Direction { get; set; } = FitnesDirection.LowerIsBetter;


        private int InitialScore => Direction == FitnesDirection.HigherIsBetter ? 0 : int.MaxValue;

        public ChromosomeWithScore<T> GetBestResult()
        {
            return _chromosomes.First();
        }

        public IEnumerable<ChromosomeWithScore<T>> GetResults()
        {
            return _chromosomes.ToList();
        }

        public void Initialize()
        {
            _fitness = GetFitness();
            SetNewChromosomes(_settings.PopulationRange);
        }

        public void Solve(int maxIterations = 1)
        {
            UpdateScore();
            Sort();
            for (var i = 0; i < maxIterations; i++)
            {
                Iteration();
            }
        }

        private void Iteration()
        {
            Mutate();
            AddNewChromosomes();
            Crossover();
            UpdateScore();
            Sort();
        }

        private void Crossover()
        {
            var from = _settings.Population - _settings.CrossoverChromosomes - _settings.NewChromosomes;
            var to = _settings.Population - _settings.NewChromosomes;
            for (var i = from; i < to; i++)
            {
                var a = _chromosomes[_random.Next(_chromosomes.Length)];
                var b = _chromosomes[_random.Next(_chromosomes.Length)];
                if (a == b)
                {
                    continue;
                }
                _chromosomes[i].Chromosome = a.Chromosome.Crossover(b.Chromosome);
            }
        }

        public override string ToString()
        {
            var sb = new StringBuilder();
            foreach (var chromosomeWithScore in _chromosomes)
            {
                sb.AppendFormat("G:{0} S:{1}", chromosomeWithScore.Chromosome, chromosomeWithScore.Score);
                sb.AppendLine();
            }
            return sb.ToString();
        }

        protected abstract IFitness<T> GetFitness();

        protected abstract T GetNewChromosome();

        private void AddNewChromosomes()
        {
            SetNewChromosomes(_settings.NewChromosomesRange);
        }

        private void Mutate()
        {
            if (_settings.MutationChromosomes == 0)
                return;

            for (var i = _settings.MutationChromosomesRange.From; i < _settings.MutationChromosomesRange.To; i++)
            {
                var pos = _random.Next(0, _settings.BodyRange.To);
                _chromosomes[i].Score = InitialScore;
                _chromosomes[i].Chromosome = _chromosomes[pos].Chromosome.Mutate();
            }
        }

        private void SetNewChromosomes(Range range)
        {
            for (var i = range.From; i < range.To; i++)
            {
                _chromosomes[i] = new ChromosomeWithScore<T>
                {
                    Chromosome = GetNewChromosome(),
                    Score = InitialScore
                };
            }
        }

        private void Sort()
        {
            if (Direction == FitnesDirection.LowerIsBetter)
                Array.Sort(_chromosomes, (a, b) => a.Score - b.Score);
            else
                Array.Sort(_chromosomes, (a, b) => b.Score - a.Score);
        }

        private void UpdateScore()
        {
            if (_settings.Strategy == GeneticAlgorithmSettings.ScoreStrategy.Parallel)
            {
                Parallel.ForEach(_chromosomes.Where(i => i.Score == InitialScore),
                    chromosomeWithScore => chromosomeWithScore.Score = _fitness.GetScore(chromosomeWithScore.Chromosome));
            }
            else
            {
                foreach (var chromosomeWithScore in _chromosomes.Where(i => i.Score == InitialScore))
                {
                    chromosomeWithScore.Score = _fitness.GetScore(chromosomeWithScore.Chromosome);
                }
            }
        }
    }
}
namespace GeneticAlgorithm
{
    public interface IChromosome<T>
    {
        T Mutate();
        T Crossover(T source);
        int Length { get; }
    }
}
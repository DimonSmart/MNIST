namespace MnistGeneticAlgorithm.NeuralNetwork
{
    public interface INeuron<out T>
    {
        Link[] Inputs { get; }
        T Value { get; }

        /// <summary>
        ///     Set only nextIterationValue
        ///     Actually value became equal next value after Itearation function call
        /// </summary>
        void Calculate();

        /// <summary>
        ///     Make Value = NextValue
        /// </summary>
        void NextIteration();


        /// <summary>
        ///     For speed calculation purposes
        ///     Calculate and return value by calling dependencies
        /// </summary>
        /// <returns></returns>
        T RecursiveCalculate();

        void Reset();
    }
}
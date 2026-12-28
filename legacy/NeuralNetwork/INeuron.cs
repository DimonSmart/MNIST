using NeuronValue = System.Int32;

namespace NeuralNetwork
{
    public interface INeuron<out T>
    {
        int[] Inputs { get; }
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
    }
}
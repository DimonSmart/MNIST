namespace NeuralNetwork
{
    public abstract class NeuronBase<T> : INeuron<T>
    {
        protected readonly INeuralNetworkData<T> Neurons;

        protected NeuronBase(INeuralNetworkData<T> neurons, int[] inputs)
        {
            Neurons = neurons;
            Inputs = inputs;
        }

        protected T NextValue { get; set; }

        public int[] Inputs { get; }
        public T Value { get; private set; }
        public abstract void Calculate();

        public void NextIteration()
        {
            Value = NextValue;
        }
    }
}
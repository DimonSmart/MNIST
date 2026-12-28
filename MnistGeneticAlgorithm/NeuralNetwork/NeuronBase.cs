namespace MnistGeneticAlgorithm.NeuralNetwork
{
    public abstract class NeuronBase<T> : INeuron<T>
    {
        protected readonly INeuralNetworkData<T> Neurons;
        protected bool CalculationInProgress;

        protected NeuronBase(INeuralNetworkData<T> neurons, Link[] inputs)
        {
            Neurons = neurons;
            Inputs = inputs;
        }

        protected T NextValue { get; set; }

        public T Value { get; private set; }
        public Link[] Inputs { get; }

        public void Calculate()
        {
            NextValue = CalculateValue();
        }

        public void NextIteration()
        {
            Value = NextValue;
        }

        public T RecursiveCalculate()
        {
            if (CalculationInProgress)
            {
                return default(T);
            }

            CalculationInProgress = true;
            var result = CalculateValueRecursive();
            CalculationInProgress = false;
            return result;
        }

        public void Reset()
        {
            Value = default(T);
            NextValue = default(T);
        }

        public abstract T CalculateValue();

        protected abstract T CalculateValueRecursive();
    }
}
namespace MnistGeneticAlgorithm.NeuralNetwork
{
    public interface INeuralNetwork : INeuralNetworkData<int>
    {
        void Do(int iterations);
    }
}
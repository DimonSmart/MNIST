namespace MnistGeneticAlgorithm.NeuralNetwork
{
    public interface INeuralNetworkData<out T>
    {
        T GetValue(int neuronIndex);
        T GetValueRecursive(int neuronIndex);
    }
}
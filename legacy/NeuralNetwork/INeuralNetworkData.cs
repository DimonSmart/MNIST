namespace NeuralNetwork
{
    public interface INeuralNetworkData<out T>
    {
        T GetValue(int index);
    }
}
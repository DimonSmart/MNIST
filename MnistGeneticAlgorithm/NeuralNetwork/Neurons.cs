using System;
using System.Linq;
using Common;

namespace MnistGeneticAlgorithm.NeuralNetwork
{
    internal static class Neurons
    {
        public static readonly Type[] Types = AppDomain.CurrentDomain.GetAssemblies()
            .SelectMany(s => s.GetTypes())
            .Where(p => typeof(INeuron<int>).IsAssignableFrom(p)).ToArray();

        public static Type GetRandomNeuronType()
        {
            return Types[Rnd.Next(Types.Length)];
        }

        public static INeuron<int> Create(Type neuronType, INeuralNetworkData<int> neurons, Link[] inputs)
        {
            return Activator.CreateInstance(neuronType, neurons, inputs) as INeuron<int>;
        }
    }
}
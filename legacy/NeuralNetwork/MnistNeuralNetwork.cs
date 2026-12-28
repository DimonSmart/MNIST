using System;
using System.Collections.Generic;
using System.Linq;
using Mnist;
// using MnistGeneticAlgorithm;

namespace NeuralNetwork
{
    public class MnistNeuralNetwork : INeuralNetwork
    {
            //private static readonly Dictionary<MnistGenType, GetNewNeuron> NeuronCreatorsMap = 
            //    new Dictionary<MnistGenType, GetNewNeuron>()
            //{
            //        {MnistGenType.Average,  (neurons, inputs) => new AverageNeuron(neurons, inputs)},
            //        {MnistGenType.Min,  (neurons, inputs) => new MinNeuron(neurons, inputs)},
            //        {MnistGenType.Max,  (neurons, inputs) => new MaxNeuron(neurons, inputs)},
            //};



        private readonly INeuron<int>[] _neurons;
        private readonly int _numberOfNeurons;
        private readonly Random _random = new Random();
        private Image _image;

        public MnistNeuralNetwork(MnistChromosome mnistChromosome)
        {
            for (int i = 0; i < mnistChromosome.Length; i++)
            {
                var mnistGen = mnistChromosome[i];
                _neurons[i] = GetNeuron(mnistGen.GenType, i);
            }
        }

        public MnistNeuralNetwork(int numberOfNeurons)
        {
            _numberOfNeurons = numberOfNeurons;
            _neurons = new INeuron<int>[numberOfNeurons];
            for (var i = 0; i < numberOfNeurons; i++)
                _neurons[i] = GetRandomNeuron(i);
        }

        public int GetValue(int index)
        {
            if (index < 0)
                throw new ArgumentOutOfRangeException();

            if (index < _image.Height*_image.Width)
                return _image[index];

            if (index < _image.Height*_image.Width + _numberOfNeurons)
                return _neurons[index].Value;

            throw new ArgumentOutOfRangeException(nameof(index));
        }

        public void Do(int iterations)
        {
            for (var i = 0; i < iterations; i++)
                DoIteration();
        }

        public void SetImage(Image image)
        {
            _image = image;
        }

        private void DoIteration()
        {
            foreach (var neuron in _neurons)
                neuron.Calculate();

            foreach (var neuron in _neurons)
                neuron.NextIteration();
        }



        private INeuron<int> GetNeuron(Type genType, int i)
        {
            // Force layered structure
            var inputs = new int[_random.Next(2, 10)];
            for (var index = 0; index < inputs.Length; index++)
            {
                inputs[index] = _random.Next(i);
            }

            return Activator.CreateInstance(genType, new Object[] { this, inputs }) as INeuron<int>;

            //return NeuronCreatorsMap[genType](this, inputs);
        }

        private INeuron<int> GetRandomNeuron(int i)
        {
            // Force layered structure
            var inputs = new int[_random.Next(2, 10)];
            for (var index = 0; index < inputs.Length; index++)
            {
                inputs[index] = _random.Next(i);
            }

            // Create random neuron
            var idx = _random.Next(NeuronCreatorsMap.Values.Count);
            return NeuronCreatorsMap.Values.ToArray()[idx](this, inputs);
        }

        public int GetResult()
        {
            return _neurons[_neurons.Length - 1].Value;
        }

        private delegate INeuron<int> GetNewNeuron(INeuralNetworkData<int> neurons, int[] inputs);
    }
}
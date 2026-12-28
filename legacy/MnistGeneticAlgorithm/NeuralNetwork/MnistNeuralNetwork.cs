using System;
using System.Collections.Generic;
using System.Drawing;
using Image = Mnist.Image;

// using MnistGeneticAlgorithm;

namespace MnistGeneticAlgorithm.NeuralNetwork
{
    public class MnistNeuralNetwork : INeuralNetwork
    {
        private readonly INeuron<int>[] _neurons;
        private readonly Random _random = new Random();
        private Image _image;

        public MnistNeuralNetwork(MnistChromosome mnistChromosome, Size imageSize)
        {
            ImageSize = imageSize;
            _neurons = new INeuron<int>[mnistChromosome.Length];
            for (var i = 0; i < mnistChromosome.Length; i++)
            {
                var mnistGen = mnistChromosome[i];
                _neurons[i] = Neurons.Create(mnistGen.NeuronType, this, mnistGen.Inputs);
            }
        }

        public MnistNeuralNetwork(int numberOfNeurons, Size imageSize)
        {
            ImageSize = imageSize;
            _neurons = new INeuron<int>[numberOfNeurons];
            for (var i = 0; i < numberOfNeurons; i++)
            {
                _neurons[i] = GetRandomNeuron(i);
            }
        }

        public Size ImageSize { get; }


        public int GetValue(int neuronIndex)
        {
            if (neuronIndex < 0)
            {
                throw new ArgumentOutOfRangeException();
            }

            if (IsImageInput(neuronIndex))
            {
                return _image[neuronIndex];
            }

            return _neurons[GetRealNeuronIndex(neuronIndex)].Value;
        }

        public int GetValueRecursive(int neuronIndex)
        {
            if (neuronIndex < 0)
            {
                throw new ArgumentOutOfRangeException();
            }

            if (IsImageInput(neuronIndex))
            {
                return _image[neuronIndex];
            }

            return _neurons[GetRealNeuronIndex(neuronIndex)].RecursiveCalculate();
        }

        public void Do(int iterations)
        {
            foreach (var neuron in _neurons)
            {
                neuron.Reset();
            }

            for (var i = 0; i < iterations; i++)
            {
                DoIteration();
            }
        }

        public int GetRealNeuronIndex(int index)
        {
            return index - ImageSize.Height*ImageSize.Width;
        }

        public int CalculateRecursive()
        {
            return _neurons[_neurons.Length - 1].RecursiveCalculate();
        }


        private bool IsImageInput(int index)
        {
            return index < ImageSize.Height*ImageSize.Width;
        }

        public void SetImage(Image image)
        {
            if (image.Width != ImageSize.Width || image.Height != ImageSize.Height)
            {
                throw new InvalidImageSizeException();
            }

            _image = image;
        }

        private void DoIteration()
        {
            foreach (var neuron in _neurons)
            {
                neuron.Calculate();
            }

            foreach (var neuron in _neurons)
            {
                neuron.NextIteration();
            }
        }


        private INeuron<int> GetRandomNeuron(int i)
        {
            // Force layered structure
            var links = new Link[_random.Next(2, 10)];
            for (var index = 0; index < links.Length; index++)
            {
                links[index] = new Link(_random.Next(i), _random.NextDouble());
            }

            // Create random neuron
            var newNeuron = Neurons.Create(Neurons.GetRandomNeuronType(), this, links);
            return newNeuron;
        }

        public int GetResult()
        {
            return _neurons[_neurons.Length - 1].Value;
        }

        public IEnumerable<INeuron<int>> GetValuableNeurons()
        {
            var result = new HashSet<INeuron<int>>();
            GetValuableNeuronsRecursive(result, _neurons[_neurons.Length - 1]);
            return result;
        }

        private void GetValuableNeuronsRecursive(HashSet<INeuron<int>> result, INeuron<int> neuron)
        {
            if (result.Contains(neuron))
            {
                return;
            }

            result.Add(neuron);

            foreach (var link in neuron.Inputs)
            {
                if (!IsImageInput(link.Input))
                {
                    GetValuableNeuronsRecursive(result, _neurons[GetRealNeuronIndex(link.Input)]);
                }
            }
        }

        public class InvalidImageSizeException : ApplicationException
        {
        }
    }
}
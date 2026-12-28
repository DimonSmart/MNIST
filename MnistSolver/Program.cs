using System;
using System.Collections.Generic;
using System.Drawing;
using System.IO;
using System.Linq;
using CommandLine;
using Mnist;
using MnistGeneticAlgorithm;
using MnistGeneticAlgorithm.NeuralNetwork;
using Newtonsoft.Json;

namespace MnistSolver
{
    public class Program
    {
        private static void Main(string[] args)
        {
            var commandLineOptions = new CommandLineOptions();
            if (!Parser.Default.ParseArgumentsStrict(args, commandLineOptions))
            {
                throw new ArgumentException("Please specify parameters file");
            }

            var mnistProblemSettings =
                JsonConvert.DeserializeObject<MnistProblemSettings>(
                    File.ReadAllText(commandLineOptions.ParametersFileName));


            var originalImages =
                MnistDataLoader.LoadData("train-images.idx3-ubyte.gzip", "train-labels.idx1-ubyte.gzip").ToArray();

            var images = new MnistImage[originalImages.Length];
            for (var i = 0; i < originalImages.Length; i++)
            {
                images[i] = new MnistImage(originalImages[i].ScaleTo(new Size(10, 10)).Pixels, originalImages[i].Label);
            }

            //var mnistProblemSettings = new MnistProblemSettings
            //{
            //    TrainForNumber = 0,
            //    ChromosomeLength = 200,
            //    NeuralNetworkIterations = 10,
            //    PositiveImages = 1000,
            //    NegativeImages = 5000,
            //    GeneticSettings = new GeneticAlgorithmSettings
            //    {
            //        Population = 200,
            //        MutationChromosomes = 50,
            //        Strategy = GeneticAlgorithmSettings.ScoreStrategy.Sequental
            //    }
            //};
            //using (TextWriter writer = File.CreateText("Params.json"))
            //{
            //    writer.WriteLine(JsonConvert.SerializeObject(mnistProblemSettings, Formatting.Indented));
            //}

            var mnistProblemData = new MnistProblemData(images, mnistProblemSettings);

            //for (int index = 0; index < mnistProblemData.MnistNumbers.Length; index++)
            //{
            //    var mnistNumber = mnistProblemData.MnistNumbers[index];
            //    char num = Convert.ToChar((int) '0' + (int) mnistNumber.Label);

            //    var fileName = $"{num}_{index}.png";
            //    mnistNumber.MakeBitmap().Save(fileName);
            //}


            var mnistGenetic = new MnistGenetic(mnistProblemData);

            mnistGenetic.Initialize();
            var bestResult = 0;
            for (var i = 0; i < 10000; i++)
            {
                mnistGenetic.Solve();

                // Console.WriteLine($"Top 10 results: {string.Join(",", mnistGenetic.GetResults().Take(100).Select(r => r.Score))}");

                var result = mnistGenetic.GetBestResult();

                if (bestResult != result.Score)
                {
                    Console.WriteLine(
                        $"Top 10 results: {string.Join(",", mnistGenetic.GetResults().Take(15).Select(r => r.Score))}");
                    Console.WriteLine($"Iteration {i} result: {result}");
                    var valuableNeurons = GetValuableNeurons(result.Chromosome, mnistProblemData.ImageSize);
                    Console.WriteLine("Neurons used:{0}", valuableNeurons.Count());

                    bestResult = result.Score;
                    result.Chromosome.SerializeToFile($"{result.Score}.mnist");
                }
                //else
                //{
                //    Console.Write(".");
                //}
            }
        }

        private static IEnumerable<INeuron<int>> GetValuableNeurons(MnistChromosome chromosome, Size size)
        {
            var network = new MnistNeuralNetwork(chromosome, size);
            return network.GetValuableNeurons();
        }
    }
}
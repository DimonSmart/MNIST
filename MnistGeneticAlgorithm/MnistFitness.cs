using System.Linq;
using GeneticAlgorithm;
using MnistGeneticAlgorithm.NeuralNetwork;

namespace MnistGeneticAlgorithm
{
    public class MnistFitness : IFitness<MnistChromosome>
    {
        private readonly MnistProblemData _mnistProblemData;

        public MnistFitness(MnistProblemData mnistProblemData)
        {
            _mnistProblemData = mnistProblemData;
        }

        public int GetScore(MnistChromosome chromosome)
        {
            var neuralNetwork = new MnistNeuralNetwork(chromosome, _mnistProblemData.ImageSize);

            var score = 0;

            var imagesForTrain = _mnistProblemData.MnistNumbers;

            foreach (var image in imagesForTrain)
            {
                neuralNetwork.SetImage(image);
                // var result = neuralNetwork.CalculateRecursive();

                neuralNetwork.Do(_mnistProblemData.ProblemSettings.NeuralNetworkIterations);
                var result = neuralNetwork.GetResult();

                // TODO: Extract number detect function with treshold
                var hasDetect = result > 0;



                var isPositiveSample = image.Label == _mnistProblemData.ProblemSettings.TrainForNumber;
                int sampleScore = 0;
                if (isPositiveSample)
                {
                    sampleScore = 255 - result;
                }
                else
                {
                    sampleScore = result;
                }

                score += sampleScore;

                // score += CalculateScore(hasDetect, isPositiveSample);
            }
            return score;
        }

        private int CalculateScore(bool hasDetect, bool positiveSample)
        {
            var score = 0;
            if (hasDetect)
            {
                if (positiveSample)
                    score += _mnistProblemData.ProblemSettings.Penalty.TruePositivePenalty;
                else
                    score += _mnistProblemData.ProblemSettings.Penalty.FalsePositivePenalty;
            }
            else
            {
                if (positiveSample)
                    score += _mnistProblemData.ProblemSettings.Penalty.FalseNegativePenalty;
                else
                    score += _mnistProblemData.ProblemSettings.Penalty.TrueNegativePenalty;
            }
            return score;
        }
    }
}
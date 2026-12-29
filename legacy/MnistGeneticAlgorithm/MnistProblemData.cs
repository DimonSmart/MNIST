using System;
using System.Drawing;
using System.Linq;
using Mnist;

namespace MnistGeneticAlgorithm
{
    public class MnistProblemData
    {
        private readonly MnistImage[] _mnistNumbers;
        public readonly Size ImageSize;

        public MnistProblemSettings ProblemSettings;

        public MnistProblemData(MnistImage[] mnistImages, MnistProblemSettings mnistProblemSettings)
        {
            ProblemSettings = mnistProblemSettings;
            _mnistNumbers = mnistImages;
            ImageSize = new Size(_mnistNumbers.First().Width, _mnistNumbers.First().Height);

            InitializeTrainImages();
        }

        public MnistImage[] MnistNumbers { get; private set; }

        private void InitializeTrainImages()
        {
            var rnd = new Random();

            MnistNumbers = _mnistNumbers.Where(c => c.Label == ProblemSettings.TrainForNumber)
                .Take(ProblemSettings.PositiveImages)
                .Union(
                    _mnistNumbers.OrderBy(x => rnd.Next())
                        .ToArray()
                        .Where(c => c.Label != ProblemSettings.TrainForNumber)
                        .Take(ProblemSettings.NegativeImages))
                .ToArray();
        }
    }
}
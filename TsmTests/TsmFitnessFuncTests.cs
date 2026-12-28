using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using GeneticAlgorithm;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using TsmGeneticAlgorihm;

namespace TsmTests
{
    [TestClass]
    public class TsmFitnessFuncTests
    {
        [TestMethod]
        public void TsmFuncTest()
        {
            var points = new List<Point>
            {
                new Point(0, 0),
                new Point(0, 5),
                new Point(5, 5),
                new Point(5, 0),
                new Point(2, 2)
            };
            var tsm = new TsmGenetic(new GeneticAlgorithmSettings(), points);
            tsm.Initialize();
            tsm.Solve(1000);
            Debug.WriteLine(tsm);

            Assert.AreEqual(16, tsm.GetBestResult().Score);
        }
    }
}
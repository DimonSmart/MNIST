using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Threading.Tasks;
using Common;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace CommonTests
{
    [TestClass]
    public class RandomWrapperTest
    {
        [TestMethod]
        public void RandomGeneralUseTest()
        {
            var duplicates = GetRandomDuplicatesCount();
            Assert.IsTrue(duplicates < 10);
        }

        private static int GetRandomDuplicatesCount(int loopNumber = 0)
        {
            var numbers = new List<int>();
            for (var i = 0; i < 100; i++)
            {
                var random = Rnd.Next(100);
                numbers.Add(random);
                Debug.WriteLine($"Loop:{loopNumber} = {random}");
            }
            var duplicates = numbers.GroupBy(i => i).OrderByDescending(ints => ints.Count()).First().Count();
            Debug.WriteLine($"Loop:{loopNumber}, Duplicates = {duplicates}");
            return duplicates;
        }


        [TestMethod]
        public void ParallelRandomGeneralUseTest()
        {
            Parallel.For(0, 100, i => GetRandomDuplicatesCount(i));
        }
    }
}
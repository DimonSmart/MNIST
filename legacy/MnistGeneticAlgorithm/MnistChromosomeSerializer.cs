using System.IO;
using System.Xml.Serialization;

namespace MnistGeneticAlgorithm
{
    public static class MnistChromosomeSerializer
    {
        private static readonly XmlSerializer Serializer = new XmlSerializer(typeof(MnistChromosomeDto));

        public static void SerializeToFile(this MnistChromosome mnistChromosome, string fileName)
        {
            var dto = new MnistChromosomeDto(mnistChromosome);
            using (var writer = new StreamWriter(fileName))
            {
                Serializer.Serialize(writer, dto);
            }
        }
    }
}
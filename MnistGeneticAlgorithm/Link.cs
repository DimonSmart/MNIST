namespace MnistGeneticAlgorithm
{
    public struct Link
    {
        public int Input;
        public double Weight;

        public Link(int input, double weight)
        {
            Input = input;
            Weight = weight;
        }

        public override string ToString()
        {
            return $"I:{Input},W:{Weight}";
        }
    }
}
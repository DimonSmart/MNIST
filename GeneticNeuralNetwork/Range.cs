namespace GeneticAlgorithm
{
    public struct Range
    {
        public readonly int From;
        public readonly int To;

        public Range(int from, int to)
        {
            From = from;
            To = to;
        }

        public static Range operator -(Range range, int offset)
        {
            return new Range(range.From - offset, range.From);
        }

        public override string ToString()
        {
            return $"F:{From}To:{To}";
        }
    }
}
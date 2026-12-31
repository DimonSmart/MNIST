using System.Collections.Immutable;
using System.Text.Json.Serialization;

namespace Mnist.Core;

public enum Activation { Linear, Tanh, Relu, LeakyRelu, Softsign, Sigmoid }
public enum Aggregation { Sum, Mean, Max, Min, AbsDifference, Product }
public enum NeuronBirthMode { SplitLink, Parallel }
public readonly record struct Link(int Source, float Weight);
public sealed record Neuron(int Id, float Bias, Activation Activation, ImmutableArray<Link> Inputs,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)] Aggregation Aggregation = Aggregation.Sum);

// Pixels use IDs [0, InputCount), ten output IDs follow. Hidden IDs are stable
// within a genome. Hidden nodes appear in topological order, then ten sinks.
public sealed record Genome(int InputCount, int NextId, ImmutableArray<Neuron> Nodes)
{
    public const int Classes = 10;
    public int HiddenCount => Nodes.Length - Classes;
    public int LinkCount => Nodes.Sum(node => node.Inputs.Length);

    public void Validate(int maxHidden = int.MaxValue, int maxLinks = int.MaxValue, int maxFanIn = int.MaxValue)
    {
        if (InputCount <= 0 || InputCount > 784 || Nodes.IsDefault ||
            HiddenCount < 0 || HiddenCount > maxHidden || NextId < InputCount + Classes)
            throw new InvalidDataException("Invalid graph dimensions.");
        var ids = new HashSet<int>();
        int links = 0;
        for (int i = 0; i < Nodes.Length; i++)
        {
            Neuron node = Nodes[i] ?? throw new InvalidDataException("Missing neuron.");
            if (!Enum.IsDefined(node.Activation) || !Enum.IsDefined(node.Aggregation) || !float.IsFinite(node.Bias) || Math.Abs(node.Bias) > 8 ||
                node.Inputs.IsDefaultOrEmpty || node.Inputs.Length > maxFanIn)
                throw new InvalidDataException("Invalid neuron.");
            bool output = i >= HiddenCount;
            if (output ? node.Id != InputCount + i - HiddenCount || (node.Activation != Activation.Linear || node.Aggregation != Aggregation.Sum)
                       : node.Id < InputCount + Classes || node.Id >= NextId)
                throw new InvalidDataException("Invalid neuron ID or output order.");
            if (!ids.Add(node.Id)) throw new InvalidDataException("Duplicate neuron ID.");
            var incoming = new HashSet<int>();
            foreach (Link link in node.Inputs)
            {
                if (link.Source < 0 || link.Source == node.Id ||
                    (link.Source >= InputCount &&
                     (link.Source < InputCount + Classes || !ids.Contains(link.Source))) ||
                    !incoming.Add(link.Source) || !float.IsFinite(link.Weight) || Math.Abs(link.Weight) > 8)
                    throw new InvalidDataException("Invalid, duplicate or cyclic dependency.");
            }
            links = checked(links + node.Inputs.Length);
            if (links > maxLinks) throw new InvalidDataException("Graph link limit exceeded.");
        }
    }
}

public sealed record GraphLimits(int InitialFanIn = 8, int MaxHidden = 128, int MaxLinks = 2048,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] int? MaxFanIn = null)
{
    public int FanInLimit => MaxFanIn ?? int.MaxValue;

    public void Validate(int inputs)
    {
        if (InitialFanIn < 1 || InitialFanIn > inputs || InitialFanIn > FanInLimit ||
            (MaxFanIn.HasValue && MaxFanIn.Value > inputs + (long)MaxHidden) || MaxHidden < 0 || MaxHidden > 4096 ||
            MaxLinks < Genome.Classes * InitialFanIn || MaxLinks > 100_000)
            throw new ArgumentException("Invalid graph limits.");
    }
}

public sealed record MutationSettings(float WeightStep = 0.22f, float LargeWeightStep = 0.8f,
    int WeightEditDivisor = 12, float StructureRate = 0.65f,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] Activation? HiddenActivation = null,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)] bool ExtendedActivations = false,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)] Aggregation HiddenAggregation = Aggregation.Sum,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)] bool EvolveAggregation = false,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)] NeuronBirthMode BirthMode = NeuronBirthMode.SplitLink,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)] bool ExtendedAggregations = false,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)] int LocalRadius = 0)
{
    public static MutationSettings Default { get; } = new();
    public void Validate()
    {
        if ((HiddenActivation is Activation activation && !Enum.IsDefined(activation)) || !Enum.IsDefined(HiddenAggregation) || !Enum.IsDefined(BirthMode) ||
            (HiddenActivation.HasValue && ExtendedActivations) || (EvolveAggregation && HiddenAggregation != Aggregation.Sum) || (ExtendedAggregations && !EvolveAggregation) ||
            !float.IsFinite(WeightStep) || WeightStep <= 0 || WeightStep > 8 ||
            !float.IsFinite(LargeWeightStep) || LargeWeightStep < WeightStep || LargeWeightStep > 8 ||
            WeightEditDivisor < 1 || WeightEditDivisor > 1024 || LocalRadius < 0 || LocalRadius > 27 ||
            !float.IsFinite(StructureRate) || StructureRate < 0 || StructureRate > 1)
            throw new ArgumentException("Invalid mutation settings.");
    }
}

public static class GenomeEvolution
{
    private const float WeightLimit = 8;
    public static Genome Create(int inputs, GraphLimits limits, ref RandomSource random, int localRadius = 0)
    {
        limits.Validate(inputs);
        int side = ValidateLocality(inputs, localRadius);
        var nodes = ImmutableArray.CreateBuilder<Neuron>(Genome.Classes);
        for (int digit = 0; digit < Genome.Classes; digit++)
        {
            var links = ImmutableArray.CreateBuilder<Link>(limits.InitialFanIn);
            var used = new HashSet<int>();
            while (links.Count < limits.InitialFanIn)
            {
                int source = ProposePixel(links, inputs, side, localRadius, ref random);
                if (used.Add(source))
                    links.Add(new Link(source, random.Signed(1f / MathF.Sqrt(limits.InitialFanIn))));
            }
            nodes.Add(new Neuron(inputs + digit, 0, Activation.Linear, links.MoveToImmutable()));
        }
        return new Genome(inputs, inputs + Genome.Classes, nodes.MoveToImmutable());
    }

    // No crossover until homologous topology alignment is deliberately designed.
    // Immutable arrays and records make unchanged nodes safe to share with parents.
    public static Genome Mutate(Genome genome, GraphLimits limits, ref RandomSource random, MutationSettings? settings = null)
    {
        settings ??= MutationSettings.Default;
        settings.Validate();
        int side = ValidateLocality(genome.InputCount, settings.LocalRadius);
        var nodes = genome.Nodes.ToBuilder();
        int nextId = genome.NextId;
        float scale = random.Unit() < 0.1f ? settings.LargeWeightStep : settings.WeightStep;
        int edits = Math.Max(1, genome.LinkCount / settings.WeightEditDivisor);
        for (int i = 0; i < edits; i++)
        {
            int n = random.Next(nodes.Count);
            var node = nodes[n];
            if (random.Unit() < 0.18f)
                nodes[n] = node with { Bias = Clamp(node.Bias + random.Signed(scale)) };
            else
            {
                int j = random.Next(node.Inputs.Length);
                var link = node.Inputs[j];
                nodes[n] = node with { Inputs = node.Inputs.SetItem(j, link with { Weight = Clamp(link.Weight + random.Signed(scale)) }) };
            }
        }
        // Structural changes occur independently of numeric mutation.
        if (random.Unit() < settings.StructureRate)
        {
            int index = random.Next(nodes.Count);
            int count = nodes.Sum(n => n.Inputs.Length);
            int hiddenCount = nodes.Count - Genome.Classes;
            Neuron node = nodes[index];
            switch (random.Next(5))
            {
                case 0 when count < limits.MaxLinks && node.Inputs.Length < limits.FanInLimit:
                {
                    int available = genome.InputCount + Math.Min(index, hiddenCount);
                    if (node.Inputs.Length >= available) break;
                    int source;
                    do source = ProposeSource(node.Inputs, genome.InputCount, available, nodes, side, settings.LocalRadius, ref random);
                    while (node.Inputs.Any(l => l.Source == source));
                    nodes[index] = node with { Inputs = node.Inputs.Add(new Link(source, random.Signed(0.5f))) };
                    break;
                }
                case 1 when node.Inputs.Length > 1:
                    nodes[index] = node with { Inputs = node.Inputs.RemoveAt(random.Next(node.Inputs.Length)) };
                    break;
                case 2 when hiddenCount < limits.MaxHidden && count < limits.MaxLinks:
                {
                    if (settings.BirthMode == NeuronBirthMode.Parallel)
                    {
                        // Add a small contribution without removing a useful existing path.
                        // Only sum targets have this near-neutral additive interpretation.
                        int available = genome.InputCount + Math.Min(index, hiddenCount);
                        int maxInputs = Math.Min(8, Math.Min(available,
                            Math.Min(limits.FanInLimit, limits.MaxLinks - count - 1)));
                        if (node.Aggregation != Aggregation.Sum || node.Inputs.Length >= limits.FanInLimit || maxInputs < 2)
                            break;
                        int fanIn = 2 + random.Next(maxInputs - 1);
                        var incoming = ImmutableArray.CreateBuilder<Link>(fanIn);
                        var used = new HashSet<int>();
                        int first = node.Inputs[random.Next(node.Inputs.Length)].Source;
                        used.Add(first);
                        float weightScale = 1f / MathF.Sqrt(fanIn);
                        incoming.Add(new Link(first, random.Signed(weightScale)));
                        while (incoming.Count < fanIn)
                        {
                            int source = ProposeSource(incoming, genome.InputCount, available, nodes, side, settings.LocalRadius, ref random);
                            if (used.Add(source)) incoming.Add(new Link(source, random.Signed(weightScale)));
                        }
                        int newId = checked(nextId++);
                        nodes[index] = node with { Inputs = node.Inputs.Add(new Link(newId, random.Signed(0.02f))) };
                        nodes.Insert(Math.Min(index, hiddenCount), new Neuron(newId, 0,
                            settings.HiddenActivation ?? Activation.Linear, incoming.MoveToImmutable(), settings.HiddenAggregation));
                        break;
                    }
                    // Insert a neuron before its target. Default mode inserts an identity; fixed nonlinear mode inserts its chosen activation.
                    // Outputs remain sinks even when the target is an output.
                    int j = random.Next(node.Inputs.Length);
                    Link link = node.Inputs[j];
                    int id = checked(nextId++);
                    int insertAt = Math.Min(index, hiddenCount);
                    nodes[index] = node with { Inputs = node.Inputs.SetItem(j, new Link(id, link.Weight)) };
                    nodes.Insert(insertAt, new Neuron(id, 0, settings.HiddenActivation ?? Activation.Linear,
                        ImmutableArray.Create(new Link(link.Source, 1)), settings.HiddenAggregation));
                    break;
                }
                case 3 when hiddenCount > 0:
                {
                    int removeAt = random.Next(hiddenCount);
                    int id = nodes[removeAt].Id;
                    nodes.RemoveAt(removeAt);
                    for (int i = removeAt; i < nodes.Count; i++)
                    {
                        var old = nodes[i];
                        var remaining = old.Inputs.RemoveAll(l => l.Source == id);
                        if (remaining.IsEmpty)
                            remaining = ImmutableArray.Create(new Link(random.Next(genome.InputCount), random.Signed(0.5f)));
                        nodes[i] = old with { Inputs = remaining };
                    }
                    break;
                }
                case 4 when hiddenCount > 0:
                {
                    int i = random.Next(hiddenCount);
                    // Choose one neuron property to evolve. The default retains the historical
                    // random sequence and allowed activation set.
                    if (settings.EvolveAggregation && random.Unit() < 0.5f)
                        nodes[i] = nodes[i] with { Aggregation = (Aggregation)random.Next(settings.ExtendedAggregations ? 6 : 4) };
                    else
                    {
                        var activation = (Activation)random.Next(settings.ExtendedActivations ? 6 : 3);
                        nodes[i] = nodes[i] with { Activation = settings.HiddenActivation ?? activation };
                    }
                    break;
                }
            }
        }
        return new Genome(genome.InputCount, nextId, nodes.ToImmutable());
    }

    // Locality is a proposal prior, not an architectural constraint. Each proposal
    // has at least a 25% chance of using the original global source distribution.
    // The disabled path consumes no additional RNG values.
    private static int ValidateLocality(int inputs, int radius)
    {
        if (radius == 0) return 0;
        int side = (int)Math.Sqrt(inputs);
        if (side * side != inputs || radius < 0 || radius >= side)
            throw new ArgumentException("Locality requires a square raw pixel input and radius less than its side.");
        return side;
    }

    private static int LocalPixel(IReadOnlyList<Link> incoming, int inputs, int side, int radius, ref RandomSource random)
    {
        if (radius == 0 || incoming.Count == 0 || random.Unit() >= 0.75f) return -1;
        // A uniformly selected existing direct-pixel anchor gives its rectangular
        // (Chebyshev) neighborhood. A hidden-neuron anchor instead falls back globally.
        int source = incoming[random.Next(incoming.Count)].Source;
        if (source >= inputs) return -1;
        int row = source / side, col = source % side;
        int minRow = Math.Max(0, row - radius), maxRow = Math.Min(side - 1, row + radius);
        int minCol = Math.Max(0, col - radius), maxCol = Math.Min(side - 1, col + radius);
        return (minRow + random.Next(maxRow - minRow + 1)) * side + minCol + random.Next(maxCol - minCol + 1);
    }

    private static int ProposePixel(IReadOnlyList<Link> incoming, int inputs, int side, int radius, ref RandomSource random)
    {
        int local = LocalPixel(incoming, inputs, side, radius, ref random);
        return local < 0 ? random.Next(inputs) : local;
    }

    private static int ProposeSource(IReadOnlyList<Link> incoming, int inputs, int available,
        ImmutableArray<Neuron>.Builder nodes, int side, int radius, ref RandomSource random)
    {
        int local = LocalPixel(incoming, inputs, side, radius, ref random);
        return local < 0 ? SourceAt(random.Next(available), inputs, nodes) : local;
    }

    private static int SourceAt(int index, int inputs, ImmutableArray<Neuron>.Builder nodes) =>
        index < inputs ? index : nodes[index - inputs].Id;
    private static float Clamp(float value) => Math.Clamp(value, -WeightLimit, WeightLimit);
}

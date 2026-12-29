using System.Globalization;
using System.Xml.Linq;

namespace Mnist.Core;

// Deterministic, self-contained SVG. The columns are only a drawing of the DAG;
// they do not impose layers on the network or change its execution.
public static class NetworkGraph
{
    private static readonly XNamespace Svg = "http://www.w3.org/2000/svg";
    private sealed record VisualNode(int Id, int Rank, string Label, string Detail, string Kind);
    private sealed record Position(double X, double Y, double Width, double Height);

    public static string RenderSvg(Champion champion, InputFeatureMode? features = InputFeatureMode.Raw)
    {
        var genome = champion.Genome;
        genome.Validate();
        var reachable = genome.Nodes.Skip(genome.HiddenCount).Select(n => n.Id).ToHashSet();
        foreach (var node in genome.Nodes.Reverse())
            if (reachable.Contains(node.Id))
                foreach (var link in node.Inputs) reachable.Add(link.Source);

        var inputs = reachable.Where(id => id < genome.InputCount).Order().ToArray();
        var ranks = inputs.ToDictionary(id => id, _ => 0);
        var nodes = inputs.Select(id => new VisualNode(id, 0, InputLabel(id, genome.InputCount, features),
            $"Input {id}", "input")).ToList();
        foreach (var neuron in genome.Nodes.Take(genome.HiddenCount).Where(n => reachable.Contains(n.Id)))
        {
            int rank = neuron.Inputs.Max(link => ranks[link.Source]) + 1;
            ranks.Add(neuron.Id, rank);
            nodes.Add(new VisualNode(neuron.Id, rank, $"N{neuron.Id} · {neuron.Activation}",
                $"{neuron.Aggregation}; bias {neuron.Bias:R}; {neuron.Inputs.Length} inputs", "hidden"));
        }
        int lastRank = ranks.Values.Max() + 1;
        foreach (var neuron in genome.Nodes.Skip(genome.HiddenCount))
        {
            int digit = neuron.Id - genome.InputCount;
            nodes.Add(new VisualNode(neuron.Id, lastRank, $"Digit {digit}",
                $"{neuron.Aggregation}; bias {neuron.Bias:R}; {neuron.Inputs.Length} inputs", "output"));
        }
        var groups = nodes.GroupBy(n => n.Rank).OrderBy(g => g.Key).ToArray();
        const int left = 30, top = 118;
        int spacing = Math.Max(244, 750 / lastRank);
        int height = Math.Max(360, top + groups.Max(g => g.Count()) * 25 + 58);
        int width = Math.Max(1000, left * 2 + lastRank * spacing + 184);
        var positions = new Dictionary<int, Position>();
        foreach (var group in groups)
        {
            var column = group.ToArray();
            double area = height - top - 48;
            for (int i = 0; i < column.Length; i++)
            {
                var node = column[i];
                double h = node.Kind == "input" ? 19 : Math.Min(38, area / column.Length - 4);
                positions.Add(node.Id, new Position(left + node.Rank * spacing,
                    top + (i + 0.5) * area / column.Length - h / 2, node.Kind == "input" ? 156 : 184, h));
            }
        }
        var main = E("svg", A("viewBox", $"0 0 {width} {height}"), A("width", width), A("height", height),
            A("font-family", "system-ui, sans-serif"), A("font-size", 12), A("role", "img"),
            A("aria-label", $"MNIST best network at generation {champion.Generation}"),
            E("title", $"MNIST · best network · generation {champion.Generation}"),
            E("style", "path:hover { stroke-opacity: 1; }"),
            E("rect", A("width", width), A("height", height), A("fill", "#ffffff")),
            Text(left, 31, FormattableString.Invariant($"MNIST · Best network · Generation {champion.Generation:N0}"), 21, "#14213d"),
            Text(left, 55, FormattableString.Invariant($"Validation accuracy {champion.Validation.Accuracy:P2} | F1 {champion.Validation.MacroF1:P2} | {features?.ToString() ?? "Unspecified features"} | {inputs.Length}/{genome.InputCount} used inputs | {champion.ActiveNeurons - Genome.Classes} hidden + {Genome.Classes} output neurons | {champion.ActiveLinks} links"), 13, "#334155"),
            Text(left, 77, "Blue: positive weight · Red dashed: negative weight · Width: absolute weight · Hover for exact value", 12, "#475569"),
            Text(left, 101, "INPUT FEATURES", 13, "#334155"),
            Text(left + lastRank * spacing, 101, "OUTPUT DIGITS", 13, "#334155"));
        if (lastRank > 1)
            main.Add(Text(left + spacing, 101, "HIDDEN NEURONS (topological layout)", 13, "#334155"));

        var activeLinks = genome.Nodes.Where(n => reachable.Contains(n.Id)).SelectMany(n => n.Inputs.Select(l => (n.Id, Link: l)));
        var edges = E("g", A("fill", "none"));
        foreach (var (target, link) in activeLinks)
        {
            var from = positions[link.Source]; var to = positions[target];
            double x1 = from.X + from.Width, y1 = from.Y + from.Height / 2;
            double x2 = to.X, y2 = to.Y + to.Height / 2;
            double control = (x1 + x2) / 2;
            var edge = E("path", A("d", FormattableString.Invariant($"M{x1:F2},{y1:F2} C{control:F2},{y1:F2} {control:F2},{y2:F2} {x2:F2},{y2:F2}")),
                A("stroke", link.Weight < 0 ? "#c04042" : link.Weight > 0 ? "#2563a6" : "#94a3b8"),
                A("stroke-width", 0.8 + Math.Sqrt(Math.Abs(link.Weight))),
                A("stroke-opacity", 0.42), A("data-source", link.Source), A("data-target", target),
                A("data-weight", link.Weight.ToString("R", CultureInfo.InvariantCulture)),
                E("title", FormattableString.Invariant($"{link.Source} → {target}: weight {link.Weight:R}")));
            if (link.Weight < 0) edge.Add(A("stroke-dasharray", "4 3"));
            edges.Add(edge);
        }
        main.Add(edges);
        foreach (var node in nodes)
        {
            var p = positions[node.Id];
            bool compact = node.Kind == "input" || p.Height < 30;
            string fill = node.Kind == "input" ? "#f1f5f9" : node.Kind == "hidden" ? "#e5f1ff" : "#dcfce7";
            var group = E("g", A("data-id", node.Id), A("data-kind", node.Kind), A("data-rank", node.Rank),
                E("title", $"{node.Label}: {node.Detail}"),
                E("rect", A("x", p.X), A("y", p.Y), A("width", p.Width), A("height", p.Height),
                    A("rx", 4), A("fill", fill), A("stroke", "#94a3b8")),
                Text(p.X + 7, p.Y + (compact ? p.Height / 2 + 4 : 15), node.Label, 11, "#14213d"));
            if (!compact) group.Add(Text(p.X + 7, p.Y + 29, node.Detail, 10, "#475569"));
            main.Add(group);
        }
        return main.ToString(SaveOptions.DisableFormatting);
    }

    private static string InputLabel(int id, int count, InputFeatureMode? mode)
    {
        if (mode is InputFeatureMode.Hog or InputFeatureMode.DeskewHog)
            return $"I{id} · cell {id / 4 % 7},{id / 28} · {id % 4 * 45}°";
        if (mode == null) return $"I{id}";
        int size = (int)Math.Sqrt(count);
        return size * size == count ? $"I{id} · pixel {id % size},{id / size}" : $"I{id}";
    }

    private static XElement E(string name, params object[] contents) => new(Svg + name, contents);
    private static XAttribute A(string name, object value) => new(name,
        value is IFormattable f ? f.ToString(null, CultureInfo.InvariantCulture) : value.ToString()!);
    private static XElement Text(double x, double y, string value, int size, string fill) =>
        E("text", A("x", x), A("y", y), A("font-size", size), A("fill", fill), value);
}

using System.Globalization;
using System.Text;
using System.Xml.Linq;

namespace Mnist.Core;

// Deterministic, self-contained SVG. The columns are only a drawing of the DAG;
// they do not impose layers on the network or change its execution.
public static class NetworkGraph
{
    private static readonly XNamespace Svg = "http://www.w3.org/2000/svg";
    private sealed record VisualNode(int Id, int Rank, string Label, string Detail, string Kind);
    private sealed record Position(double X, double Y, double Width, double Height);

    public static string RenderSvg(Champion champion, InputFeatureMode? features = InputFeatureMode.Raw, bool hideDirect = false)
    {
        var genome = champion.Genome;
        genome.Validate();
        var reachable = genome.Nodes.Skip(genome.HiddenCount).Select(n => n.Id).ToHashSet();
        foreach (var node in genome.Nodes.Reverse())
            if (reachable.Contains(node.Id))
                foreach (var link in node.Inputs) reachable.Add(link.Source);

        // Filter the presentation only: retain every hidden path and all ten
        // outputs, but omit input features which have only hidden direct links.
        var activeLinks = genome.Nodes.Where(n => reachable.Contains(n.Id))
            .SelectMany(n => n.Inputs.Select(l => (n.Id, Link: l))).ToArray();
        var visibleLinks = hideDirect
            ? activeLinks.Where(l => !(l.Link.Source < genome.InputCount && l.Id < genome.InputCount + Genome.Classes)).ToArray()
            : activeLinks;
        var inputs = visibleLinks.Select(l => l.Link.Source).Where(id => id < genome.InputCount).Distinct().Order().ToArray();
        int usedInputs = reachable.Count(id => id < genome.InputCount);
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
        int lastRank = ranks.Values.DefaultIfEmpty(0).Max() + 1;
        foreach (var neuron in genome.Nodes.Skip(genome.HiddenCount))
        {
            int digit = neuron.Id - genome.InputCount;
            int hiddenInputs = neuron.Inputs.Count(l => l.Source >= genome.InputCount);
            string detail = hideDirect
                ? $"{hiddenInputs} hidden / {neuron.Inputs.Length} total inputs"
                : $"{neuron.Aggregation}; bias {neuron.Bias:R}; {neuron.Inputs.Length} inputs";
            nodes.Add(new VisualNode(neuron.Id, lastRank, $"Digit {digit}", detail, "output"));
        }
        var groups = nodes.GroupBy(n => n.Rank).OrderBy(g => g.Key).ToArray();
        const int left = 30;
        int top = hideDirect ? 143 : 118;
        int spacing = Math.Max(244, 750 / lastRank);
        int height = Math.Max(360, top + groups.Max(g => g.Count()) * (hideDirect ? 43 : 25) + 58);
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
            Text(left, 31, FormattableString.Invariant($"MNIST · {(hideDirect ? "Hidden paths only" : "Best network")} · Generation {champion.Generation:N0}"), 21, "#14213d"),
            Text(left, 55, FormattableString.Invariant($"Validation accuracy {champion.Validation.Accuracy:P2} | F1 {champion.Validation.MacroF1:P2} | {features?.ToString() ?? "Unspecified features"} | {usedInputs}/{genome.InputCount} used inputs | {champion.ActiveNeurons - Genome.Classes} hidden + {Genome.Classes} output neurons | {champion.ActiveLinks} links"), 13, "#334155"),
            Text(left, 77, "Blue: positive weight · Red dashed: negative weight · Width: absolute weight · Hover for exact value", 12, "#475569"),
            Text(left, top - 17, "INPUT FEATURES", 13, "#334155"),
            Text(left + lastRank * spacing, top - 17, "OUTPUT DIGITS", 13, "#334155"));
        if (hideDirect)
            main.Add(Text(left, 101, $"{activeLinks.Length - visibleLinks.Length} direct input → output links hidden · {visibleLinks.Length} links shown · {inputs.Length} input features shown · network unchanged", 13, "#3b5274"));
        if (lastRank > 1)
            main.Add(Text(left + spacing, top - 17, "HIDDEN NEURONS (topological layout)", 13, "#334155"));

        var edges = E("g", A("fill", "none"));
        var nodeRanks = nodes.ToDictionary(n => n.Id, n => n.Rank);
        var columnPositions = groups.ToDictionary(g => g.Key, g => g.Select(n => positions[n.Id]).OrderBy(p => p.Y).ToArray());
        var usedLanes = new HashSet<(int Rank, double Y)>();
        foreach (var (target, link) in visibleLinks)
        {
            var from = positions[link.Source]; var to = positions[target];
            double x1 = from.X + from.Width, y1 = from.Y + from.Height / 2;
            double x2 = to.X, y2 = to.Y + to.Height / 2;
            string path = Route(x1, y1, x2, y2, nodeRanks[link.Source], nodeRanks[target],
                hideDirect, columnPositions, usedLanes, top, height - 48);
            var edge = E("path", A("d", path),
                A("stroke", link.Weight < 0 ? "#c04042" : link.Weight > 0 ? "#2563a6" : "#94a3b8"),
                A("stroke-width", 0.8 + Math.Sqrt(Math.Abs(link.Weight))),
                A("stroke-opacity", hideDirect ? 0.78 : 0.42), A("data-source", link.Source), A("data-target", target),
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
            string fill = node.Kind == "input" ? "#f1f5f9" : node.Kind == "hidden" ? "#e5f1ff" :
                hideDirect && !visibleLinks.Any(l => l.Id == node.Id) ? "#f1f5f9" : "#dcfce7";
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

    // In the focused view, route a skip connection through a free gap of each
    // intervening column. Otherwise a line behind an unrelated neuron can look
    // as if it ended there. This is simply column-local spacing, not a graph
    // layout algorithm; adjacent connections retain their ordinary curves.
    private static string Route(double x1, double y1, double x2, double y2,
        int sourceRank, int targetRank, bool avoidNodes,
        Dictionary<int, Position[]> columns, HashSet<(int Rank, double Y)> usedLanes, double top, double bottom)
    {
        var path = new StringBuilder(FormattableString.Invariant($"M{x1:F2},{y1:F2}"));
        double previousX = x1, previousY = y1;
        void Curve(double x, double y)
        {
            double mid = (previousX + x) / 2;
            path.Append(FormattableString.Invariant($" C{mid:F2},{previousY:F2} {mid:F2},{y:F2} {x:F2},{y:F2}"));
            previousX = x; previousY = y;
        }
        if (avoidNodes)
            for (int rank = sourceRank + 1; rank < targetRank; rank++)
            {
                if (!columns.TryGetValue(rank, out var boxes)) continue;
                double left = boxes[0].X - 3, right = boxes.Max(p => p.X + p.Width) + 3;
                double ideal = y1 + (y2 - y1) * (left - x1) / (x2 - x1);
                var gaps = new List<double>();
                void AddGap(double start, double end)
                {
                    if (end < start) return;
                    if (end - start < 12) { gaps.Add((start + end) / 2); return; }
                    for (double y = Math.Ceiling(start + 5); y <= end - 5; y += 7) gaps.Add(y);
                }
                double edge = top;
                foreach (var box in boxes)
                {
                    AddGap(edge, box.Y);
                    edge = box.Y + box.Height;
                }
                AddGap(edge, bottom);
                double lane = gaps.Count == 0 ? top - 4 : gaps.OrderBy(y => usedLanes.Contains((rank, y)))
                    .ThenBy(y => Math.Abs(y - ideal)).First();
                usedLanes.Add((rank, lane));
                Curve(left, lane);
                path.Append(FormattableString.Invariant($" L{right:F2},{lane:F2}"));
                previousX = right; previousY = lane;
            }
        Curve(x2, y2);
        return path.ToString();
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

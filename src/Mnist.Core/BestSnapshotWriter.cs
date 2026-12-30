using System.Text.Json;

namespace Mnist.Core;

// The live best is intentionally independent of the heavier resumable checkpoint.
// A fixed coalescing window starts at the first improvement, not at every one.
public sealed class BestSnapshotWriter
{
    private readonly string _directory;
    private readonly ExperimentConfig _config;
    private readonly bool _visualize;
    private readonly TimeProvider _clock;
    private Champion? _pending;
    private Champion? _saved;
    private long _windowStart;

    public BestSnapshotWriter(string directory, ExperimentConfig config, bool visualize = false,
        TimeProvider? clock = null)
    {
        _directory = directory;
        _config = config;
        _visualize = visualize;
        _clock = clock ?? TimeProvider.System;
        string path = Path.Combine(directory, "best.json");
        if (File.Exists(path))
        {
            _saved = Read(path);
            if (_saved.Genome.InputCount != config.Resolution * config.Resolution)
                throw new InvalidDataException("Saved best input size differs from the run.");
            // A previous run may have been stopped without requesting visualization.
            if (_visualize) WriteGraph(_saved);
        }
    }

    public static Champion Read(string path)
    {
        using var stream = File.OpenRead(path);
        var champion = JsonSerializer.Deserialize<Champion>(stream, CheckpointStore.Json)
            ?? throw new InvalidDataException("Empty best model.");
        var graph = new GraphEvaluator(champion.Genome);
        if (champion.Generation < 1 || graph.ActiveNeurons != champion.ActiveNeurons ||
            graph.ActiveLinks != champion.ActiveLinks || !double.IsFinite(champion.Validation.Loss))
            throw new InvalidDataException("Invalid best model.");
        return champion;
    }

    // Called at complete-generation boundaries. The best criterion is exactly the
    // evolutionary validation objective, not a separately selected accuracy peak.
    public void Observe(Champion? champion)
    {
        var current = _pending ?? _saved;
        if (champion != null && (current == null ||
            champion.Objective(_config.LinkPenalty, _config.AccuracyWeight) < current.Objective(_config.LinkPenalty, _config.AccuracyWeight)))
        {
            if (_pending == null) _windowStart = _clock.GetTimestamp();
            _pending = champion;
        }
        if (_pending != null && _clock.GetElapsedTime(_windowStart) >= TimeSpan.FromMinutes(1))
            Flush();
    }

    // Flush on graceful completion, Ctrl+C and time-budget stop, including
    // short runs. Never replace a better snapshot with a stale checkpoint.
    public void Flush()
    {
        if (_pending is not Champion best) return;
        CheckpointStore.WriteJson(Path.Combine(_directory, "best.json"), best);
        if (_visualize) WriteGraph(best);
        _saved = best;
        _pending = null;
    }

    private void WriteGraph(Champion champion) => CheckpointStore.WriteText(
        Path.Combine(_directory, "best-network.svg"), NetworkGraph.RenderSvg(champion, _config.Features));
}

using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace Mnist.Core;

public static class CheckpointStore
{
    public static readonly JsonSerializerOptions Json = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        WriteIndented = false,
        IgnoreReadOnlyProperties = true,
        Converters = { new JsonStringEnumConverter() }
    };

    public static Checkpoint Load(string path)
    {
        using var stream = File.OpenRead(path);
        Checkpoint checkpoint = JsonSerializer.Deserialize<Checkpoint>(stream, Json) ??
            throw new InvalidDataException("Empty checkpoint.");
        checkpoint.Validate();
        return checkpoint;
    }

    public static void Save(string path, Checkpoint checkpoint)
    {
        checkpoint.Validate();
        WriteJson(path, checkpoint);
    }

    public static void WriteJson<T>(string path, T value) => AtomicWrite(path, stream => JsonSerializer.Serialize(stream, value, Json));

    public static void WriteText(string path, string value) =>
        AtomicWrite(path, stream =>
        {
            using var writer = new StreamWriter(stream, new UTF8Encoding(false), leaveOpen: true);
            writer.Write(value);
        });

    // Same-directory temporary file, flush the new data before replacement.
    // Never truncate the previous valid checkpoint if serialization/IO fails.
    private static void AtomicWrite(string path, Action<Stream> write)
    {
        string full = Path.GetFullPath(path);
        string directory = Path.GetDirectoryName(full)!;
        Directory.CreateDirectory(directory);
        string temp = Path.Combine(directory, "." + Path.GetFileName(full) + "." + Guid.NewGuid().ToString("N") + ".tmp");
        try
        {
            using (var stream = new FileStream(temp, FileMode.CreateNew, FileAccess.Write, FileShare.None))
            {
                write(stream);
                stream.Flush(flushToDisk: true);
            }
            File.Move(temp, full, overwrite: true);
        }
        finally
        {
            File.Delete(temp);
        }
    }
}

using System.Security.Cryptography;

namespace Mnist.Cli;

internal static class OfficialTest
{
    private static readonly (string Name, string Sha256)[] Files =
    [
        ("t10k-images-idx3-ubyte.gz", "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6"),
        ("t10k-labels-idx1-ubyte.gz", "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6")
    ];

    private static bool Valid(string path, string expected)
    {
        if (!File.Exists(path)) return false;
        using var stream = File.OpenRead(path);
        return Convert.ToHexString(SHA256.HashData(stream)).Equals(expected, StringComparison.OrdinalIgnoreCase);
    }

    public static async Task Download(string directory, CancellationToken token)
    {
        Directory.CreateDirectory(directory);
        using var http = new HttpClient { Timeout = TimeSpan.FromMinutes(2) };
        foreach ((string name, string sha) in Files)
        {
            string path = Path.Combine(directory, name);
            if (Valid(path, sha)) continue;
            if (File.Exists(path)) throw new InvalidDataException($"Existing file does not match official MNIST SHA-256: {path}");
            string temp = path + "." + Guid.NewGuid().ToString("N") + ".tmp";
            try
            {
                using var input = await http.GetStreamAsync("https://storage.googleapis.com/cvdf-datasets/mnist/" + name, token);
                using (var output = File.Create(temp)) await input.CopyToAsync(output, token);
                if (!Valid(temp, sha)) throw new InvalidDataException($"Downloaded file has unexpected SHA-256: {name}");
                File.Move(temp, path);
            }
            finally { File.Delete(temp); }
        }
    }

    public static bool IsVerified(string directory) =>
        Files.All(file => Valid(Path.Combine(directory, file.Name), file.Sha256));
}

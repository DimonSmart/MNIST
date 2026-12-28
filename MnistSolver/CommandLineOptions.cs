using CommandLine;

namespace MnistSolver
{
    internal class CommandLineOptions
    {
        [Option('p', "param", Required = true,
            HelpText = "JSON formatted file with parameters")]
        public string ParametersFileName { get; set; }
    }
}
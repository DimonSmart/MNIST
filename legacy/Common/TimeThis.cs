using System;
using System.Diagnostics;

namespace Common
{
    public class TimeThis : IDisposable
    {
        private readonly Stopwatch _stopwatch = new Stopwatch();

        public TimeThis()
        {
            _stopwatch.Start();
        }

        public void Dispose()
        {
            _stopwatch.Stop();
            WriteTime(_stopwatch.Elapsed);
        }

        public void WriteTime(TimeSpan timeSpan)
        {
            Console.WriteLine($"Time elapsed: {timeSpan}");
        }
    }
}
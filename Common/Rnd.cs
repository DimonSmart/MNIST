using System;

namespace Common
{
    public static class Rnd
    {
        [ThreadStatic] private static Random _random;

        private static readonly Random _globalRandom = new Random();
        private static readonly object _lockObject = new object();

        static Rnd()
        {
            _random = new Random();
        }

        private static void Initialize()
        {
            if (_random != null)
                return;

            lock (_lockObject)
            {
                if (_random != null)
                    return;

                _random = new Random(_globalRandom.Next());
            }
        }

        public static int Next(int max)
        {
            Initialize();
            return _random.Next(max);
        }

        public static int Next(int min, int max)
        {
            Initialize();
            return _random.Next(min, max);
        }
    }
}
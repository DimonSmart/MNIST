namespace Mnist.Core;

/// <summary>Genetic selection settings. Null in a checkpoint means the historical defaults.</summary>
public sealed record SelectionSettings(double EliteFraction = .10, double ImmigrantFraction = .05,
    double ParentPoolFraction = .50, int TournamentSize = 2, int ValidationTopK = 3, bool KeepChampion = true)
{
    public static SelectionSettings Default { get; } = new();

    // Preserve the exact historic integer division for the default fractions.
    public int EliteCount(int population) => EliteFraction == .10 ? Math.Max(1, population / 10) :
        EliteFraction == 0 ? 0 : Math.Max(1, (int)Math.Floor(population * EliteFraction));
    public int ImmigrantCount(int population) => ImmigrantFraction == .05 ? Math.Max(1, population / 20) :
        ImmigrantFraction == 0 ? 0 : Math.Max(1, (int)Math.Floor(population * ImmigrantFraction));
    public int ParentCount(int population) => ParentPoolFraction == .50 ? population / 2 :
        Math.Max(1, (int)Math.Floor(population * ParentPoolFraction));

    public void Validate(int population)
    {
        if (!double.IsFinite(EliteFraction) || EliteFraction < 0 || EliteFraction >= 1 ||
            !double.IsFinite(ImmigrantFraction) || ImmigrantFraction < 0 || ImmigrantFraction >= 1 ||
            !double.IsFinite(ParentPoolFraction) || ParentPoolFraction <= 0 || ParentPoolFraction > 1 ||
            TournamentSize < 1 || TournamentSize > 128 || ValidationTopK < 1 || ValidationTopK > 4096 ||
            EliteCount(population) + ImmigrantCount(population) + (KeepChampion ? 1 : 0) >= population)
            throw new ArgumentException("Invalid selection settings; reserve at least one offspring slot.");
    }
}

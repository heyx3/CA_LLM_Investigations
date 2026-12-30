"""Write a rule database (search_rules.py prune) as C++ source files, to be compiled into a
C++ project.

    python scripts/export_rules_cpp.py                          # out/rule_search/database.npz -> its cpp/
    python scripts/export_rules_cpp.py --out ../MyGame/Source
    python scripts/export_rules_cpp.py --families loop level

Three files, always written together, everything in namespace Moore2DDatabase:

    Moore2DDatabase.h     what other code includes: the structs, the array sizes,
                          RuleFamilies (each family's name and tooltip, where its rules
                          sit, and its parameters with theirs and their CellBounds),
                          GetRuleBank(i), which unpacks one rule, and FindBestRules(...),
                          which is ordered_families.nearest in C++, and FindBestRule(...),
                          which draws one of the nearest.  Define MOORE_2D_DATABASE_API
                          to export them all from a DLL, or import them, and
                          MOORE_2D_DATABASE_ASSERT to replace assert()
    Moore2DDatabase.cpp   defines the two arrays of packed data, and the functions
    Moore2DDatabase.inl   the elements of those arrays, for the .cpp only

Each rule is eight 64-bit words of RuleBankBits (one line of the .inl) and one 32-bit
number of RuleBankParameters.  Bit i % 64 of word i // 64 is the new state for pattern
i = own * 256 + neighbour byte (rulesets/life.py).  The number holds the rule's parameters
(studies/ordered_families.py), up to four, one per byte, first lowest.  Which ones they are
depends on the family, and a byte's 0-254 runs from the smallest to the largest value that
parameter has in the family: RuleFamilies has both ends, as the first and last of its CellBounds.

Plain arrays of numbers compile many times faster than an array of structs with a
std::bitset each.  The .cpp leaves the .inl out when it is read by an IDE's code analysis
instead of a compiler, and the .inl is blank unless one of its two parts is asked for, so
editors never parse the data.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ca3d.studies import ordered_families   # noqa: E402

NAME = 'Moore2DDatabase'        # the namespace, and the files' name
PER_RULE = 4                    # parameters that fit in a rule's number

# The files' text; @WORDS@ are filled in by `to_cpp`
HEADER = """\
//Generated output of an external project; don't edit by hand.
//Requires C++20.

//If running in clangd, recommend adding '-D_CLANGD=1'
//   to the CompileFlags in your .clangd file.
//This will reduce code-analysis bloat.

#pragma once

#include <array>
#include <bitset>
#include <cstdint>
#include <span>

//If you want to attach DLL import/export statements to stuff, define this token.
#ifndef MOORE_2D_DATABASE_API
    #define MOORE_2D_DATABASE_API
#endif

//If you want to use a different assert macro (e.g. Unreal's 'check'), define this token.
#ifndef MOORE_2D_DATABASE_ASSERT
    #include <cassert>
    #define MOORE_2D_DATABASE_ASSERT assert
#endif

//The results of a large search across possible 2D Moore rulesets.
//There are 2^512 possible ones so this is nowhere near complete,
//    but we have a wide variety of rules sorted into broad families
//    and then by 1-4 parameters within each family.
//
//There are also some helpers: tooltips, FindBestRules(), FindBestRule()
namespace @NAME@
{
    inline constexpr std::uint32_t NRuleBanks = @N_BANKS@,
                                   NRuleFamilies = @N_FAMILIES@,
                                   MaxRuleParameters = @PER_RULE@;

    //The data for each 'RuleParameter::CellBounds'.
    namespace CellBounds
    {
@BOUNDS@
    }

    //One way of classifying rules within a single family, as a scalar.
    //You can call "Normalize()" to map reported values to the 0-1 range.
    struct RuleParameter
    {
        const char *Name, *Tooltip;

        //Rulesets are grouped into buckets along this parameter, with uneven spacing.
        //This array contains the bounds of those buckets:
        //   the first value is the min parameter across the entire family,
        //   intermediate values indicate the starting value for each subsequent bucket,
        //   and the last value is the max across the entire family.
        std::span<const float> CellBounds;

        constexpr float Min() const { return CellBounds.front(); }
        constexpr float Max() const { return CellBounds.back(); }

        //Maps actual parameter values to the range 0-1, giving every bucket an equal share of that range.
        MOORE_2D_DATABASE_API float Normalize(float value) const;
        //Maps a linear 0-1 value to actual parameter values,
        //   based on this family's parameter range and nonlinear distribution.
        //The inverse of 'Normalize()'.
        MOORE_2D_DATABASE_API float Denormalize(float t) const;
    };

    //A general kind of behavior that rulesets can exhibit.
    //Within each family are 0-4 "parameters" to further specify the behavior.
    //Each ruleset goes into one family and has a value for each of that family's parameters.
    struct RuleFamily
    {
        const char *Name, *Tooltip;
        std::uint32_t FirstIdx, Count;

        std::uint32_t NParameters;
        std::array<RuleParameter, MaxRuleParameters> Parameters;
    };

    inline constexpr RuleFamily RuleFamilies[NRuleFamilies] = {
@FAMILIES@
    };


    //The packed data for every rule, grouped by family.
    //Use 'GetRuleBank()' to extract data from it.
    MOORE_2D_DATABASE_API extern const std::uint64_t RuleBankBits[NRuleBanks][8];
    MOORE_2D_DATABASE_API extern const std::uint32_t RuleBankParameters[NRuleBanks];

    struct RuleBankData
    {
        //The new state for each pattern, indexed by (self << 8) | neighborByte.
        //Neighbor bits, with rows going down:
        //    7 6 5
        //    4 . 3
        //    2 1 0
        std::bitset<512> Bits;

        std::uint32_t FamilyIdx;

        //This rule's values for each of the 0-4 parameters in its family.
        //They were originally unorm8 values, so precision is range/256.
        std::array<float, MaxRuleParameters> Parameters;
    };

    //Unpacks one rule given its global index (from 0 to NRuleBanks-1).
    MOORE_2D_DATABASE_API RuleBankData GetRuleBank(std::uint32_t ruleIdx);

    //Finds up to the best N rules in the given family,
    //   matching against the given desired parameters.
    //Outputs into the given span of results (from best- to worst-matching),
    //   and returns how many results were actually found
    //   (almost always will match the size of the span).
    //
    //Parameter values should be normalized 0-1 (see 'RuleParameter::Normalize()').
    //Importance values are also 0-1, where 0 means "has no bearing".
    //
    //Equally-good rules are ordered by their index,
    //   but you can shuffle that by passing a nonzero seed.
    //
    //'outScore' may be either empty, or a parallel array to 'outRuleBankIdcs'
    //   which stores the error score of each element (smaller is better).
    MOORE_2D_DATABASE_API int FindBestRules(int familyIdx,
                                            std::span<const float> paramTargets, std::span<const float> paramImportances,
                                            std::span<int> outRuleBankIdcs, std::span<float> outScore,
                                            std::uint32_t seed = 0);

    //Picks one rule in the given family that closely matches the desired parameters,
    //   and returns its global index.
    //See 'FindBestRules()' for an explanation of the targets and importances.
    //
    //The function picks up to the N best options (1 by default),
    //   then selects among them with uniform-randomness.
    //Randomness is controlled with 'seed' (0 by default),
    //   including to break ties when gathering the N rules.
    //
    //'outError', if given, will report the chosen rule's weighted distance
    //   from your target parameters.
    //If 0, then it matched them perfectly.
    //If 1, then all the relevant parameters were on opposite extremes of the slider.
    MOORE_2D_DATABASE_API int FindBestRule(int familyIdx,
                                           std::span<const float> paramTargets, std::span<const float> paramImportances,
                                           std::uint32_t seed = 0, int nChoices = 1,
                                           float* outError = nullptr);
}
"""

SOURCE = """\
//Generated output of an external project; don't edit by hand.
#include "@NAME@.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <numeric>
#include <vector>


//The database is an enormous literal array of bytes,
//   which we hide from code-analysis tools.
//This is why we recommend '-D_CLANGD=1' over in the header.
#if defined(__INTELLISENSE__) || defined(__RESHARPER__) || defined(__JETBRAINS_IDE__) || defined(_CLANGD)
    #define MOORE_2D_DATABASE_INTELLISENSE 1
#else
    #define MOORE_2D_DATABASE_INTELLISENSE 0
#endif

namespace @NAME@
{
    #if MOORE_2D_DATABASE_INTELLISENSE
        const std::uint64_t RuleBankBits[NRuleBanks][8] = { };
        const std::uint32_t RuleBankParameters[NRuleBanks] = { };
    #else
        const std::uint64_t RuleBankBits[NRuleBanks][8] = {
            #define CAHRD_BITS
            #include "@NAME@.inl"
            #undef CAHRD_BITS
        };
        const std::uint32_t RuleBankParameters[NRuleBanks] = {
            #define CAHRD_PARAMETERS
            #include "@NAME@.inl"
            #undef CAHRD_PARAMETERS
        };
    #endif


    namespace
    {
        //Whether this platform's bitset stores its bits in the same order as our packed words.
        //If so then unpacking a rule is just a bit_cast.
        constexpr bool BitsetMatchesWords =
            std::bit_cast<std::array<std::uint64_t, 8>>(std::bitset<512>{ 0x0123456789abcdef })[0] == 0x0123456789abcdef;

        //Converts packed words to a bitset, regardless of the bitset's memory layout.
        std::bitset<512> UnpackBits(const std::uint64_t (&words)[8])
        {
            if constexpr (BitsetMatchesWords)
            {
                return std::bit_cast<std::bitset<512>>(std::to_array(words));
            }
            else
            {
                std::bitset<512> output;
                for (std::uint32_t i = 0; i < 512; ++i)
                    output[i] = ((words[i / 64] >> (i % 64)) & 1) != 0;
                return output;
            }
        }

        //Turns simple seeds (e.g. a counter) into random-looking numbers.
        //This is the finalizer from MurmurHash3. Note that it leaves 0 unchanged.
        std::uint32_t ScrambleBits(std::uint32_t u)
        {
            u ^= u >> 16;
            u *= 0x85ebca6bu;
            u ^= u >> 13;
            u *= 0xc2b2ae35u;
            u ^= u >> 16;
            return u;
        }
    }

    float RuleParameter::Normalize(float value) const
    {
        MOORE_2D_DATABASE_ASSERT(CellBounds.size() >= 2);
        if (Max() <= Min())
            return 0.0f;

        //Find the bucket. Values outside the family's range use the first or last one.
        auto innerBounds = CellBounds.subspan(1, CellBounds.size() - 2);
        auto bucketI = static_cast<std::size_t>(std::upper_bound(innerBounds.begin(), innerBounds.end(), value) -
                                                innerBounds.begin());

        //Get the interpolant within the bucket, then across all buckets.
        float bucketMin = CellBounds[bucketI],
              bucketMax = CellBounds[bucketI + 1],
              localT = (value - bucketMin) / (bucketMax - bucketMin);
        return (bucketI + localT) / (CellBounds.size() - 1);
    }
    float RuleParameter::Denormalize(float t) const
    {
        MOORE_2D_DATABASE_ASSERT(CellBounds.size() >= 2);
        int nBuckets = static_cast<int>(CellBounds.size()) - 1,
            bucketI = std::clamp(static_cast<int>(t * nBuckets), 0, nBuckets - 1);

        //Get the interpolant *within* the bucket.
        float localT = (t * nBuckets) - bucketI;

        //Interpolate across the bucket.
        float bucketMin = CellBounds[bucketI],
              bucketMax = CellBounds[bucketI + 1];
        return bucketMin + ((bucketMax - bucketMin) * localT);
    }

    RuleBankData GetRuleBank(std::uint32_t ruleIdx)
    {
        std::uint32_t familyIdx = 0;
        while (ruleIdx >= RuleFamilies[familyIdx].FirstIdx + RuleFamilies[familyIdx].Count)
            familyIdx += 1;
        const auto& family = RuleFamilies[familyIdx];

        RuleBankData output{ UnpackBits(RuleBankBits[ruleIdx]), familyIdx, { } };

        for (std::uint32_t i = 0; i < family.NParameters; ++i)
        {
            const auto& parameter = family.Parameters[i];
            std::uint32_t steps = (RuleBankParameters[ruleIdx] >> (8 * i)) & 0xff;
            output.Parameters[i] = parameter.Min() + ((parameter.Max() - parameter.Min()) * (steps / 254.0f));
        }

        return output;
    }

    int FindBestRules(int familyIdx,
                      std::span<const float> paramTargets, std::span<const float> paramImportances,
                      std::span<int> outRuleBankIdcs, std::span<float> outScore,
                      std::uint32_t seed)
    {
        seed = ScrambleBits(seed);

        //Check on the spans.
        MOORE_2D_DATABASE_ASSERT(outScore.empty() || outScore.size() == outRuleBankIdcs.size());
        MOORE_2D_DATABASE_ASSERT(paramTargets.size() == paramImportances.size());
        if (outRuleBankIdcs.empty())
            return 0;

        //Grab the family.
        MOORE_2D_DATABASE_ASSERT(familyIdx >= 0 && familyIdx < static_cast<int>(NRuleFamilies));
        const auto& family = RuleFamilies[familyIdx];
        MOORE_2D_DATABASE_ASSERT(family.NParameters == paramTargets.size());

        //Whether or not the user wants 'outScore', we need it as a temp array during sorting.
        //Its memory is kept for later calls.
        thread_local std::vector<float> _outScore;
        if (outScore.empty())
        {
            _outScore.resize(outRuleBankIdcs.size());
            outScore = _outScore;
        }

        //Precompute the exponents used to weight each param.
        std::array<double, MaxRuleParameters> paramCurves{ };
        for (std::uint32_t paramI = 0; paramI < family.NParameters; ++paramI)
            if (paramImportances[paramI] > 0)
                paramCurves[paramI] = 1.0 / paramImportances[paramI];

        //Equally-good rules are kept in the order we visit them, so randomize that order.
        //Start at a random rule and take steps of a random size, wrapping around.
        //If the step size has no common factors with the rule count,
        //   every rule is visited exactly once.
        //A seed of 0 visits the rules in their original order.
        std::uint32_t ruleI = seed % family.Count,
                      ruleStep = 1 + ((seed / family.Count) % family.Count);
        while (std::gcd(ruleStep, family.Count) != 1)
            ruleStep += 1;
        ruleStep %= family.Count;

        //If the database becomes much bigger, we may need spatial acceleration
        //   to narrow down the search for the best fits.
        //For now we can just check every rule in the family.
        int nSoFar = 0,
            nMax = static_cast<int>(outRuleBankIdcs.size());
        for (std::uint32_t i = 0; i < family.Count;    ++i, ruleI = (ruleI + ruleStep) % family.Count)
        {
            auto rule = GetRuleBank(family.FirstIdx + ruleI);

            //Compute the error score at double-precision due to the potential high exponents involved.
            //Compare *normalized* values, so that each error ranges from 0 to 1,
            //   due to our exponent-based weighting.
            double error = 0;
            for (std::uint32_t paramI = 0; paramI < family.NParameters; ++paramI)
            {
                if (paramImportances[paramI] <= 0)
                    continue;

                float value = family.Parameters[paramI].Normalize(rule.Parameters[paramI]);
                error += std::pow(std::abs(value - paramTargets[paramI]), paramCurves[paramI]);
            }
            float errorF = static_cast<float>(error);

            //If the error is impressively low, add it as an option.
            //We could do binary search, but in practice the output list is usually tiny.
            //It might even be faster to do a branchless linear search!
            int insertionI = 0;
            while (insertionI < nSoFar && outScore[insertionI] <= errorF)
                insertionI += 1;
            if (insertionI < nMax)
            {
                //Push the subsequent ones back by one. If the list is full then the last one drops off.
                nSoFar = std::min(nSoFar + 1, nMax);
                for (int pushI = nSoFar - 1; pushI > insertionI; --pushI)
                {
                    outRuleBankIdcs[pushI] = outRuleBankIdcs[pushI - 1];
                    outScore[pushI] = outScore[pushI - 1];
                }

                //Insert the new one.
                outRuleBankIdcs[insertionI] = static_cast<int>(family.FirstIdx + ruleI);
                outScore[insertionI] = errorF;
            }
        }

        return nSoFar;
    }

    int FindBestRule(int familyIdx,
                     std::span<const float> paramTargets, std::span<const float> paramImportances,
                     std::uint32_t seed, int nChoices,
                     float* outError)
    {
        MOORE_2D_DATABASE_ASSERT(familyIdx >= 0 && familyIdx < static_cast<int>(NRuleFamilies));
        MOORE_2D_DATABASE_ASSERT(nChoices > 0);
        nChoices = std::clamp(nChoices, 1, static_cast<int>(RuleFamilies[familyIdx].Count));

        //Find the best choices. The list's memory is kept for later calls.
        thread_local std::vector<int> choices;
        choices.resize(nChoices);
        int nFound = FindBestRules(familyIdx, paramTargets, paramImportances, choices, { }, seed);
        MOORE_2D_DATABASE_ASSERT(nFound > 0);

        //Offset the seed so that this choice is unrelated to the search order,
        //   and so that a seed of 0 doesn't always pick the best match.
        int chosenRule = choices[ScrambleBits(seed + 0x9e3779b9u) % nFound];

        if (outError != nullptr)
        {
            const auto& family = RuleFamilies[familyIdx];
            auto rule = GetRuleBank(static_cast<std::uint32_t>(chosenRule));

            float totalError = 0,
                  totalImportance = 0;
            for (std::uint32_t paramI = 0; paramI < family.NParameters; ++paramI)
            {
                if (paramImportances[paramI] <= 0)
                    continue;

                float value = family.Parameters[paramI].Normalize(rule.Parameters[paramI]);
                totalError += paramImportances[paramI] * std::abs(value - paramTargets[paramI]);
                totalImportance += paramImportances[paramI];
            }
            *outError = (totalImportance > 0) ? (totalError / totalImportance) : 0.0f;
        }

        return chosenRule;
    }
}
"""

ROWS = """\
//Generated output of an external project; don't edit by hand.
//The data of the "Cellular Automata Hierarchical Rule Definitions", for @NAME@.cpp only.
#ifdef CAHRD_BITS
@BITS@
#endif
#ifdef CAHRD_PARAMETERS
@PARAMETERS@
#endif
"""


def bits_row(table):
    """A rule's eight words: entry i of the table is bit i % 64 of word i // 64."""
    return ','.join(f'0x{int(w):x}' for w in np.packbits(table, bitorder='little').view('<u8')) + ','


def number(x):
    """A C++ float literal that reads back as the same float."""
    return str(np.float32(x)) + 'f'


def text(x):
    """A C++ string literal."""
    return json.dumps(x)


def bounds_name(family, parameter):
    """The C++ array holding a parameter's cell bounds."""
    return f'{family.capitalize()}_{parameter.capitalize()}'


def pack(values):
    """(N,) uint32 from (N, up to 4) parameters of one family: one byte each, first lowest,
    0-254 running from each column's smallest to its largest value."""
    values = np.asarray(values, np.float64)
    low, high = values.min(axis=0), values.max(axis=0)
    steps = np.rint((values - low) / np.where(high > low, high - low, 1) * 254).astype(np.uint32)
    return (steps << (8 * np.arange(values.shape[1], dtype=np.uint32))).sum(axis=1, dtype=np.uint32)


def data_lines(tables, packed):
    """The .inl's two parts for some rules: a line of words per rule, and lines of 16 numbers."""
    numbers = [f'0x{int(t):x},' for t in packed]
    return [bits_row(t) for t in tables], [''.join(numbers[i:i + 16]) for i in range(0, len(numbers), 16)]


def to_cpp(pools, parameters):
    """{file name: text} for {family: (N, 512) tables} and {family: {parameter: (N,) values}}."""
    families, packed, bounds, first = [], [], [], 0
    for family, tables in pools.items():
        values = parameters[family]
        packed.append(pack(np.column_stack(list(values.values()))))
        bounds += [f'        inline constexpr float {bounds_name(family, name)}[] = '
                   f'{{ {", ".join(map(number, ordered_families.cell_bounds(family, name, v)))} }};' for name, v in values.items()]
        lines = ',\n'.join(f'                {{ "{name}", {text(ordered_families.PARAMETERS[family][name])},\n'
                          f'                  CellBounds::{bounds_name(family, name)} }}' for name in values)
        families.append(f'        {{\n            "{family}", {text(ordered_families.FAMILY_TOOLTIPS[family])},\n'
                        f'            {first}, {len(tables)},\n'
                        f'            {len(values)}, {{{{\n{lines}\n            }}}}\n        }},')
        first += len(tables)
    bits, numbers = data_lines(np.concatenate(list(pools.values())), np.concatenate(packed))
    words = {'@NAME@': NAME, '@N_BANKS@': str(first), '@N_FAMILIES@': str(len(families)), '@PER_RULE@': str(PER_RULE),
             '@BOUNDS@': '\n'.join(bounds),
             '@FAMILIES@': '\n'.join(families), '@BITS@': '\n'.join(bits), '@PARAMETERS@': '\n'.join(numbers)}
    files = {}
    for suffix, body in (('.h', HEADER), ('.cpp', SOURCE), ('.inl', ROWS)):
        for word, value in words.items():
            body = body.replace(word, value)
        files[NAME + suffix] = body
    return files


def write(folder, pools, parameters):
    """Write the three files; returns the size of the .inl in bytes."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in to_cpp(pools, parameters).items():
        (folder / name).write_text(text, encoding='utf-8', newline='\n')
    return (folder / f'{NAME}.inl').stat().st_size


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--database', type=Path, metavar='FILE', default=ROOT / 'out' / 'rule_search' / 'database.npz')
    parser.add_argument('--out', type=Path, metavar='FOLDER', help="where to write (default: cpp/ beside the database)")
    parser.add_argument('--families', nargs='+', metavar='FAMILY', choices=ordered_families.FAMILIES,
                        help='only these families, in this order (default: all of them)')
    args = parser.parse_args()

    pools, parameters = ordered_families.read_database(args.database)
    out = args.out or args.database.parent / 'cpp'
    if args.families:
        absent = [f for f in args.families if f not in pools]
        if absent:
            parser.error(f'no family {", ".join(absent)}; there are {", ".join(pools)}')
        pools = {k: pools[k] for k in dict.fromkeys(args.families)}
    size = write(out, pools, parameters)
    print(f'{sum(map(len, pools.values()))} rules in {len(pools)} families, .inl {size / 1e6:.2f} MB -> {out}')


if __name__ == '__main__':
    main()

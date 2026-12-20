#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace neri::lyricalign {

/** Log probabilities are stored negated in 16 bits with this step; the lowest value is -64 */
constexpr float kScoreStep = 1.0f / 1024;

/** Model output: one frame every 20 ms, each with the log probabilities of the pronunciation symbols, id 0 is the blank. Written by packScores */
struct FrameScores {
    const uint16_t* values = nullptr;
    int frames = 0;
    int symbols = 0;
    /** Log odds of someone singing versus nobody per frame, above 0 means singing; older models do not have this column */
    const float* voicing = nullptr;

    const uint16_t* row(int frame) const { return values + static_cast<std::size_t>(frame) * symbols; }
    float at(int frame, int symbol) const { return -kScoreStep * static_cast<float>(row(frame)[symbol]); }
};

/** Pronunciation symbols in order; unitEnds[i] is where the symbols of unit i end, lineEnds[i] is where the units of line i end */
struct Lyrics {
    std::vector<int> symbols;
    std::vector<int> unitEnds;
    std::vector<int> lineEnds;
    /** Fillers in brackets: they may be missing or overlap the lead vocal; empty means everything is regular text */
    std::vector<uint8_t> asides;

    bool aside(int unit) const { return !asides.empty() && asides[unit] != 0; }
    int units() const { return static_cast<int>(unitEnds.size()); }
    int lines() const { return static_cast<int>(lineEnds.size()); }
    int firstSymbol(int unit) const { return unit == 0 ? 0 : unitEnds[unit - 1]; }
    int firstUnit(int line) const { return line == 0 ? 0 : lineEnds[line - 1]; }
    int symbolCount(int line) const;

    /** The ends never go backwards or out of range, every unit has at least one symbol, every line at least one regular unit, and all ids are within the model's range */
    bool valid(int symbolKinds) const;
};

/** However unlikely a symbol is, its log probability counts as no lower than this, so that one sound cannot ruin a line */
constexpr float kLowestLogProbability = -7.0f;

/** How far, per frame, vocals outside the lyrics lie below the most likely symbol; too little steals the lyrics, too much lets backing vocals drag them along */
constexpr float kForeignVoiceCost = 1.0f;

/** The frames of the first and the last symbol of a unit; -1 for units not aligned and for skipped fillers */
struct Span {
    int first = -1;
    int last = -1;
    /** The highest log probability of every symbol within its own frames, added up */
    float evidence = 0.0f;
};

/** A line start within this many frames of the time in the lyrics costs nothing, beyond that a little per frame up to a limit */
constexpr int kHintSlackFrames = 15;
constexpr float kHintFrameCost = 0.5f;
constexpr float kMaxHintCost = 10.0f;

/** The frame at which a line roughly starts. When the audio has a cut and it is unclear on which side of it the line lies, there are two different possible times */
struct LineHint {
    int frame = 0;
    int otherFrame = 0;

    int distance(int from) const { return std::min(std::abs(from - frame), std::abs(from - otherFrame)); }

    float cost(int from) const {
        return std::min(kHintFrameCost * static_cast<float>(std::max(distance(from) - kHintSlackFrames, 0)), kMaxHintCost);
    }
};

/** By default every line must be sung and there are no times to go by */
struct LineRules {
    /** Lines missing from the audio may be skipped whole; every unit of such a line is -1 */
    bool mayBeMissing = false;
    /** Empty, or one per line. The further away the more it costs, but with a limit, so a wrong time cannot beat a sound that is clearly heard */
    std::vector<LineHint> hints;
};

/**
 * Aligns the whole lyrics within [firstFrame, endFrame) and writes the result to spans, one per unit
 * Vocals that are not in the lyrics may lie between lines; returns false and leaves spans unchanged when it does not fit
 */
bool alignLines(
    const FrameScores& scores,
    const Lyrics& lyrics,
    int firstFrame,
    int endFrame,
    const LineRules& rules,
    std::vector<Span>& spans
);

/** The highest probability of every symbol of the regular text of this line within its frames, as a geometric mean, 0 to 1 */
float lineConfidence(const Lyrics& lyrics, int line, const std::vector<Span>& spans);

} // namespace neri::lyricalign

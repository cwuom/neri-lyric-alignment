#include "lyricalign/neri_lyricalign_ctc.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>

namespace neri::lyricalign {
namespace {

constexpr float kImpossible = -std::numeric_limits<float>::infinity();
/** Cost of skipping a group of fillers; without a cost, softly sung fillers would be skipped too */
constexpr float kSkippedAsideCost = 16.0f;
/** Cost of skipping a whole line, plus a part per symbol. Too small and indistinct lines are skipped; too large and lines missing from the audio squeeze into others */
constexpr float kMissingLineCost = 30.0f;
constexpr float kMissingSymbolCost = 4.0f;
/** When nobody is heard for this many frames on both sides in the middle of a line, waiting any longer costs a little per frame: a line of lyrics rarely spans an interlude. Held notes show no symbol either, so the cost is small */
constexpr int kPauseFrames = 35;
constexpr float kPauseFrameCost = 0.1f;
/** A blank probability below this means someone was heard */
constexpr float kHeardBlank = 0.5f;
/** The traceback table takes at most this much, enough for an ordinary song; longer ones are recomputed section by section from the back */
constexpr std::size_t kMaxBacktrackBytes = 12u * 1024 * 1024;
/** Upper limit for states times frames; beyond it the computation takes seconds. Ordinary songs use less than a tenth */
constexpr std::size_t kMaxCells = std::size_t{1} << 30;

/**
 * Unrolls the lines to align into one chain of states: blanks between symbols, and "vocals outside the lyrics" before and after every line
 * In every frame the path can stay, go to the next state, or jump over one state that may be left out
 */
struct StateChain {
    /** Which probability of the frame to use; `symbols` means vocals outside the lyrics, one more than that a pause inside a line */
    std::vector<int> column;
    std::vector<int> unit;
    /** 0 when the previous state may be left out, otherwise minus infinity */
    std::vector<float> skipCost;
    /** The first symbol of every line when there are line times to go by */
    struct Entrance {
        int state;
        LineHint hint;
    };
    std::vector<Entrance> entrances;
    /** Shortcuts past a whole group of fillers or a whole line. At most one leads into every state */
    struct Detour {
        int from;
        int to;
        float cost;
        /** When a line starts here, which of `entrances` it is */
        int entrance = -1;
    };
    std::vector<Detour> detours;

    void add(int source, bool previousOptional, int owner) {
        column.push_back(source);
        skipCost.push_back(previousOptional ? 0.0f : kImpossible);
        unit.push_back(owner);
    }

    int size() const { return static_cast<int>(column.size()); }

    int detourInto(int state) const {
        return std::find_if(detours.begin(), detours.end(), [&](const Detour& way) { return way.to == state; })->from;
    }
};

StateChain buildChain(const Lyrics& lyrics, const LineRules& rules, int foreignVoice) {
    const int pause = foreignVoice + 1;
    StateChain chain;
    chain.add(foreignVoice, false, -1);
    // belongs to the blank and symbol just added
    const auto landAfterAsides = [&](int before) {
        const int blank = chain.size() - 2;
        chain.detours.push_back({before, blank, kSkippedAsideCost});
        if (chain.column[blank + 1] != chain.column[before]) {
            chain.detours.push_back({before, blank + 1, kSkippedAsideCost});
        }
    };
    for (int line = 0; line < lyrics.lines(); ++line) {
        int previous = -1;
        int beforeAsides = -1;
        const int beforeLine = chain.size() - 1;
        if (!rules.hints.empty()) {
            chain.entrances.push_back({beforeLine + 2, rules.hints[line]});
        }
        for (int unit = lyrics.firstUnit(line); unit < lyrics.lineEnds[line]; ++unit) {
            if (lyrics.aside(unit) && beforeAsides < 0) {
                beforeAsides = chain.size() - 1;
            }
            for (int i = lyrics.firstSymbol(unit); i < lyrics.unitEnds[unit]; ++i) {
                const int symbol = lyrics.symbols[i];
                // A blank before the line has started is not a pause
                chain.add(previous < 0 ? 0 : pause, false, -1);
                // Two identical neighbouring symbols need a blank between them to be told apart
                chain.add(symbol, symbol != previous, unit);
                previous = symbol;
                if (beforeAsides >= 0 && !lyrics.aside(unit)) {
                    if (beforeAsides == beforeLine && !rules.hints.empty()) {
                        // The fillers at the start were not sung and the line starts at this symbol. Wait in the blank before the fillers; the distance to the time in the lyrics is known only on entry
                        chain.detours.push_back({beforeLine + 1, chain.size() - 1, kSkippedAsideCost, line});
                    } else {
                        landAfterAsides(beforeAsides);
                    }
                    beforeAsides = -1;
                }
            }
        }
        chain.add(0, false, -1);
        if (beforeAsides >= 0) {
            chain.detours.push_back({beforeAsides, chain.size() - 1, kSkippedAsideCost});
        }
        chain.add(foreignVoice, true, -1);
        if (rules.mayBeMissing) {
            const float symbols = static_cast<float>(lyrics.symbolCount(line));
            chain.detours.push_back({beforeLine, chain.size() - 1, kMissingLineCost + kMissingSymbolCost * symbols});
        }
    }
    return chain;
}

/** Stored in the traceback table: this step took a shortcut */
constexpr int kDetour = 3;

/** 2 bits per cell: how many states the best path goes back in this frame */
class Backtrack {
public:
    Backtrack(int frames, int states)
        : stride_((static_cast<std::size_t>(states) + 3) / 4), bits_(stride_ * frames, 0) {}

    void store(int frame, const std::vector<uint8_t>& steps) {
        uint8_t* row = bits_.data() + stride_ * frame;
        for (std::size_t i = 0; i < stride_; ++i) {
            const uint8_t* four = steps.data() + 4 * i;
            row[i] = static_cast<uint8_t>(four[0] | four[1] << 2 | four[2] << 4 | four[3] << 6);
        }
    }

    int step(int frame, int state) const {
        return bits_[stride_ * frame + (state >> 2)] >> ((state & 3) * 2) & 3;
    }

    /** How many frames fit below the limit, at least one */
    static int framesThatFit(int states) {
        return static_cast<int>(std::max<std::size_t>(kMaxBacktrackBytes / ((static_cast<std::size_t>(states) + 3) / 4), 1));
    }

private:
    std::size_t stride_;
    std::vector<uint8_t> bits_;
};

/** The best way into this cell: stay, one step, or over one state; entering is the cost of coming from another state */
struct Arrival {
    float score;
    uint8_t step;
};

inline Arrival bestArrival(const float* previous, int state, float skipCost, float entering) {
    const float stay = previous[state];
    const float next = previous[state - 1] - entering;
    const float skip = previous[state - 2] + skipCost - entering;
    const float better = next > stay ? next : stay;
    return {skip > better ? skip : better, static_cast<uint8_t>(skip > better ? 2 : (next > stay ? 1 : 0))};
}

/** One frame of the dynamic programme. The arrays do not overlap and the loop has no branches, so the compiler can vectorise it */
void advance(
    const float* __restrict previous,
    const float* __restrict emission,
    const float* __restrict skipCost,
    float* __restrict current,
    uint8_t* __restrict steps,
    int states
) {
    for (int s = 0; s < states; ++s) {
        const Arrival arrival = bestArrival(previous, s, skipCost[s], 0.0f);
        current[s] = arrival.score + emission[s];
        steps[s] = arrival.step;
    }
}

/** Whether nobody is heard around each frame */
std::vector<uint8_t> quietFrames(const FrameScores& scores, int firstFrame, int frames) {
    const float limit = -std::log(kHeardBlank) / kScoreStep;
    std::vector<uint8_t> quiet(frames, 1);
    int clearedTo = 0;
    for (int t = 0; t < frames; ++t) {
        if (static_cast<float>(scores.row(firstFrame + t)[0]) > limit) {
            const int end = std::min(t + kPauseFrames + 1, frames);
            std::fill(quiet.begin() + std::max(clearedTo, t - kPauseFrames), quiet.begin() + end, 0);
            clearedTo = end;
        }
    }
    return quiet;
}

/** Computes the best score of every state frame by frame, and can start again from any stored frame */
class Search {
public:
    Search(const FrameScores& scores, const StateChain& chain, int firstFrame, std::vector<uint8_t> quiet)
        : scores_(scores), chain_(chain), firstFrame_(firstFrame), states_(chain.size()),
          // Two cells of minus infinity in front, so looking back one or two states needs no bounds check
          bufferA_(states_ + 2, kImpossible), bufferB_(states_ + 2, kImpossible),
          emission_(states_), row_(scores.symbols + 2), quiet_(std::move(quiet)), steps_((static_cast<std::size_t>(states_) + 3) / 4 * 4, 0) {}

    void start() {
        std::fill(bufferA_.begin(), bufferA_.end(), kImpossible);
        loadEmission(0);
        std::copy(emission_.begin(), emission_.begin() + 3, totals());
    }

    std::vector<float> save() { return {totals(), totals() + states_}; }

    void restore(const std::vector<float>& saved) { std::copy(saved.begin(), saved.end(), totals()); }

    /** Computes frame `frame` and returns where every state came from */
    const std::vector<uint8_t>& advanceTo(int frame) {
        loadEmission(frame);
        float* current = bufferB_.data() + 2;
        advance(totals(), emission_.data(), chain_.skipCost.data(), current, steps_.data(), states_);
        for (const auto& entrance : chain_.entrances) {
            const int s = entrance.state;
            const Arrival arrival = bestArrival(totals(), s, chain_.skipCost[s], entrance.hint.cost(firstFrame_ + frame));
            current[s] = arrival.score + emission_[s];
            steps_[s] = arrival.step;
        }
        for (const auto& way : chain_.detours) {
            const float late = way.entrance < 0 ? 0.0f : chain_.entrances[way.entrance].hint.cost(firstFrame_ + frame);
            const float score = totals()[way.from] - way.cost - late + emission_[way.to];
            if (score > current[way.to]) {
                current[way.to] = score;
                steps_[way.to] = kDetour;
            }
        }
        std::swap(bufferA_, bufferB_);
        return steps_;
    }

    /** The last symbol, the blank after it and vocals outside the lyrics can all be the end; -1 when the end cannot be reached */
    int finalState() {
        const float* end = totals() + states_;
        const float* best = std::max_element(end - 3, end);
        return std::isfinite(*best) ? static_cast<int>(best - totals()) : -1;
    }

private:
    float* totals() { return bufferA_.data() + 2; }

    void loadEmission(int frame) {
        const uint16_t* values = scores_.row(firstFrame_ + frame);
        // Subtracting the same number from every state does not change the path; totals stay small and single precision is enough
        const int best = *std::min_element(values, values + scores_.symbols);
        for (int symbol = 0; symbol < scores_.symbols; ++symbol) {
            row_[symbol] = kScoreStep * static_cast<float>(best - values[symbol]);
        }
        row_[scores_.symbols] = -kForeignVoiceCost;
        row_[scores_.symbols + 1] = row_[0] - (quiet_[frame] ? kPauseFrameCost : 0.0f);
        for (int state = 0; state < states_; ++state) {
            emission_[state] = row_[chain_.column[state]];
        }
    }

    const FrameScores& scores_;
    const StateChain& chain_;
    int firstFrame_;
    int states_;
    std::vector<float> bufferA_;
    std::vector<float> bufferB_;
    std::vector<float> emission_;
    std::vector<float> row_;
    std::vector<uint8_t> quiet_;
    std::vector<uint8_t> steps_;
};

/**
 * The best path of the whole stretch, given step by step from the last frame backwards
 *
 * Only one section of the traceback table is kept. The scores at the start of every section are stored, and going back into an earlier section recomputes it from there
 */
class BestPath {
public:
    BestPath(const FrameScores& scores, const StateChain& chain, int firstFrame, int frames)
        : chain_(chain), search_(scores, chain, firstFrame, quietFrames(scores, firstFrame, frames)),
          blockFrames_(std::min(Backtrack::framesThatFit(chain.size()), frames)), backtrack_(blockFrames_, chain.size()) {
        search_.start();
        for (int frame = 1; frame < frames; ++frame) {
            if (frame % blockFrames_ == 0) {
                saved_.push_back(search_.save());
            }
            backtrack_.store(frame % blockFrames_, search_.advanceTo(frame));
        }
        state = search_.finalState();
        blockStart_ = (frames - 1) / blockFrames_ * blockFrames_;
    }

    /** State in the current frame; -1 when there is no path at all */
    int state = -1;

    /** Go back from `frame` to the frame before it; returns how many states back */
    int stepBack(int frame) {
        if (frame < blockStart_) {
            replay(blockStart_ - blockFrames_);
        }
        int back = backtrack_.step(frame - blockStart_, state);
        if (back == kDetour) {
            back = state - chain_.detourInto(state);
        }
        state -= back;
        return back;
    }

private:
    void replay(int start) {
        if (start == 0) {
            search_.start();
        } else {
            search_.restore(saved_[static_cast<std::size_t>(start / blockFrames_ - 1)]);
        }
        for (int frame = std::max(start, 1); frame < start + blockFrames_; ++frame) {
            backtrack_.store(frame - start, search_.advanceTo(frame));
        }
        blockStart_ = start;
    }

    const StateChain& chain_;
    Search search_;
    int blockFrames_;
    Backtrack backtrack_;
    /** From the second section on, the scores of the frame right before each section */
    std::vector<std::vector<float>> saved_;
    int blockStart_ = 0;
};

} // namespace

int Lyrics::symbolCount(int line) const {
    const int first = firstUnit(line);
    return unitEnds[lineEnds[line] - 1] - firstSymbol(first);
}

bool Lyrics::valid(int symbolKinds) const {
    const auto increasesTo = [](const std::vector<int>& ends, std::size_t total) {
        int previous = 0;
        for (const int end : ends) {
            if (end <= previous) {
                return false;
            }
            previous = end;
        }
        return !ends.empty() && static_cast<std::size_t>(previous) == total;
    };
    const bool wellFormed = increasesTo(unitEnds, symbols.size()) && increasesTo(lineEnds, unitEnds.size()) &&
        (asides.empty() || asides.size() == unitEnds.size()) &&
        std::all_of(symbols.begin(), symbols.end(), [&](int symbol) { return symbol > 0 && symbol < symbolKinds; });
    for (int line = 0; wellFormed && !asides.empty() && line < lines(); ++line) {
        if (std::find(asides.begin() + firstUnit(line), asides.begin() + lineEnds[line], 0) == asides.begin() + lineEnds[line]) {
            return false;
        }
    }
    return wellFormed;
}

bool alignLines(
    const FrameScores& scores,
    const Lyrics& lyrics,
    int firstFrame,
    int endFrame,
    const LineRules& rules,
    std::vector<Span>& spans
) {
    const StateChain chain = buildChain(lyrics, rules, scores.symbols);
    const int frames = endFrame - firstFrame;
    if (frames <= 0 || chain.size() < 3 || static_cast<std::size_t>(frames) * chain.size() > kMaxCells) {
        return false;
    }
    BestPath path(scores, chain, firstFrame, frames);
    if (path.state < 0) {
        return false;
    }
    spans.assign(lyrics.units(), Span{});
    float heard = kLowestLogProbability;
    for (int t = frames - 1; t >= 0; --t) {
        const int state = path.state;
        const int back = t > 0 ? path.stepBack(t) : 0;
        if (const int unit = chain.unit[state]; unit >= 0) {
            Span& span = spans[unit];
            span.first = firstFrame + t;
            span.last = std::max(span.last, firstFrame + t);
            heard = std::max(heard, scores.at(firstFrame + t, chain.column[state]));
            if (back > 0 || t == 0) {
                span.evidence += heard;
                heard = kLowestLogProbability;
            }
        }
    }
    return true;
}

float lineConfidence(const Lyrics& lyrics, int line, const std::vector<Span>& spans) {
    float sum = 0.0f;
    int count = 0;
    for (int unit = lyrics.firstUnit(line); unit < lyrics.lineEnds[line]; ++unit) {
        if (lyrics.aside(unit)) {
            continue;
        }
        if (spans[unit].first < 0) {
            return 0.0f;
        }
        sum += spans[unit].evidence;
        count += lyrics.unitEnds[unit] - lyrics.firstSymbol(unit);
    }
    return count == 0 ? 0.0f : std::exp(sum / static_cast<float>(count));
}

} // namespace neri::lyricalign

#include "lyricalign/neri_lyricalign_words.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>

namespace neri::lyricalign {
namespace {

/** A line may start this many frames earlier or end this many later than first placed, but not past its neighbours */
constexpr int kLeadFrames = 10;
constexpr int kTailFrames = 25;
/** Within this many frames on each side, find where the probability is most concentrated */
constexpr int kReachFrames = 10;
/** Upper limit for frames times states. Ordinary lines use less than a tenth; larger ones stay as they are */
constexpr std::size_t kMaxCells = std::size_t{1} << 19;

/** A line is sung in [first, last] */
struct LinePlace {
    int line;
    int first;
    int last;
};

std::vector<LinePlace> sungPlaces(const Lyrics& lyrics, const std::vector<Span>& spans) {
    std::vector<LinePlace> places;
    for (int line = 0; line < lyrics.lines(); ++line) {
        LinePlace place{line, -1, -1};
        for (int unit = lyrics.firstUnit(line); unit < lyrics.lineEnds[line]; ++unit) {
            if (spans[unit].first >= 0) {
                place.first = place.first < 0 ? spans[unit].first : place.first;
                place.last = spans[unit].last;
            }
        }
        if (place.first >= 0) {
            places.push_back(place);
        }
    }
    return places;
}

/** The chain of states of a line: vocals outside the lyrics, blank, symbol, blank, symbol ... blank, vocals outside the lyrics */
struct LineChain {
    /** Which symbol's probability to use, -1 is vocals outside the lyrics */
    std::vector<int> column;
    /** 1 when the previous state may be left out, otherwise 0 */
    std::vector<double> skip;
    /** The units that are sung, and the state of their first symbol */
    std::vector<int> unit;
    std::vector<int> onset;

    LineChain(const Lyrics& lyrics, int line, const std::vector<Span>& spans) {
        add(-1, false);
        int previous = -1;
        for (int i = lyrics.firstUnit(line); i < lyrics.lineEnds[line]; ++i) {
            if (spans[i].first < 0) {
                continue;
            }
            unit.push_back(i);
            onset.push_back(static_cast<int>(column.size()) + 1);
            for (int k = lyrics.firstSymbol(i); k < lyrics.unitEnds[i]; ++k) {
                add(0, false);
                // Two identical neighbouring symbols need a blank between them to be told apart
                add(lyrics.symbols[k], lyrics.symbols[k] != previous);
                previous = lyrics.symbols[k];
            }
        }
        add(0, false);
        add(-1, true);
    }

    int size() const { return static_cast<int>(column.size()); }

private:
    void add(int source, bool previousOptional) {
        column.push_back(source);
        skip.push_back(previousOptional ? 1.0 : 0.0);
    }
};

/** The sum of the probabilities of all ways to sing it. Every frame is divided by its own total so that products do not shrink; the divisors are kept to join the two passes */
class Likelihoods {
public:
    /** hint is roughly where the line starts, null when there is none */
    Likelihoods(const FrameScores& scores, const LineChain& chain, const LineHint* hint, int firstFrame, int frames)
        : chain_(chain), frames_(frames), states_(chain.size()),
          emission_(cells()), forward_(cells()), total_(frames), punctuality_(frames, 1.0) {
        for (int frame = 0; frame < frames_; ++frame) {
            if (hint != nullptr) {
                punctuality_[frame] = std::exp(-static_cast<double>(hint->cost(firstFrame + frame)));
            }
            const uint16_t* row = scores.row(firstFrame + frame);
            const int best = *std::min_element(row, row + scores.symbols);
            for (int state = 0; state < states_; ++state) {
                const int column = chain_.column[state];
                const float cost = column < 0 ? kForeignVoiceCost : kScoreStep * static_cast<float>(row[column] - best);
                emission_[at(frame, state)] = std::exp(-static_cast<double>(cost));
            }
        }
    }

    /** The probability of every unit starting at every frame, ordered by unit; empty when there is no way at all */
    std::vector<std::vector<double>> onsets() {
        if (!runForward()) {
            return {};
        }
        std::vector<std::vector<double>> result(chain_.onset.size(), std::vector<double>(frames_));
        std::vector<double> backward(states_ + 2, 0.0);
        std::vector<double> next(states_ + 2, 0.0);
        std::fill(backward.begin() + states_ - 3, backward.begin() + states_, 1.0);
        for (int frame = frames_ - 1; frame >= 0; --frame) {
            double all = 0.0;
            for (int state = 0; state < states_; ++state) {
                all += forward_[at(frame, state)] * backward[state];
            }
            all *= total_[frame];
            if (!(all > 0.0)) {
                return {};
            }
            for (std::size_t i = 0; i < result.size(); ++i) {
                const int state = chain_.onset[i];
                result[i][frame] = entering(frame, state) * emission_[at(frame, state)] * backward[state] / all;
            }
            stepBack(frame, backward, next);
            std::swap(backward, next);
        }
        return result;
    }

private:
    std::size_t cells() const { return static_cast<std::size_t>(frames_) * states_; }
    std::size_t at(int frame, int state) const { return static_cast<std::size_t>(frame) * states_ + state; }

    /** The discount for entering state: the further a line starts from the time in the lyrics, the less likely */
    double discount(int frame, int state) const { return state == chain_.onset.front() ? punctuality_[frame] : 1.0; }

    /** The probability of arriving in state exactly at this frame; the first three states can be the start */
    double entering(int frame, int state) const {
        if (frame == 0) {
            return state < 3 ? discount(frame, state) : 0.0;
        }
        const double* previous = forward_.data() + at(frame - 1, 0);
        const double arriving = (state > 0 ? previous[state - 1] : 0.0) + (state > 1 ? chain_.skip[state] * previous[state - 2] : 0.0);
        return arriving * discount(frame, state);
    }

    bool runForward() {
        for (int frame = 0; frame < frames_; ++frame) {
            double* current = forward_.data() + at(frame, 0);
            double sum = 0.0;
            for (int state = 0; state < states_; ++state) {
                const double staying = frame > 0 ? forward_[at(frame - 1, state)] : 0.0;
                current[state] = (staying + entering(frame, state)) * emission_[at(frame, state)];
                sum += current[state];
            }
            if (!(sum > 0.0)) {
                return false;
            }
            std::transform(current, current + states_, current, [sum](double value) { return value / sum; });
            total_[frame] = sum;
        }
        return true;
    }

    /** Go back from frame to the one before; backward has two zeros at its end */
    void stepBack(int frame, const std::vector<double>& backward, std::vector<double>& previous) const {
        const double* emission = emission_.data() + at(frame, 0);
        double largest = 0.0;
        for (int state = 0; state < states_; ++state) {
            double sum = emission[state] * backward[state];
            if (state + 1 < states_) {
                sum += discount(frame, state + 1) * emission[state + 1] * backward[state + 1];
            }
            if (state + 2 < states_) {
                sum += discount(frame, state + 2) * chain_.skip[state + 2] * emission[state + 2] * backward[state + 2];
            }
            previous[state] = sum;
            largest = std::max(largest, sum);
        }
        if (largest > 0.0) {
            std::transform(previous.begin(), previous.end(), previous.begin(), [largest](double value) { return value / largest; });
        }
    }

    const LineChain& chain_;
    int frames_;
    int states_;
    std::vector<double> emission_;
    std::vector<double> forward_;
    std::vector<double> total_;
    std::vector<double> punctuality_;
};

/** First find the short stretch with the most probability, then take its median, so the result does not stick to an edge */
int likeliestFrame(const std::vector<double>& chance) {
    const int frames = static_cast<int>(chance.size());
    std::vector<double> before(frames + 1, 0.0);
    std::partial_sum(chance.begin(), chance.end(), before.begin() + 1);
    const auto from = [](int center) { return std::max(center - kReachFrames, 0); };
    const auto to = [frames](int center) { return std::min(center + kReachFrames + 1, frames); };
    int best = 0;
    for (int center = 1; center < frames; ++center) {
        if (before[to(center)] - before[from(center)] > before[to(best)] - before[from(best)]) {
            best = center;
        }
    }
    const double middle = (before[from(best)] + before[to(best)]) / 2;
    const auto found = std::lower_bound(before.begin() + from(best) + 1, before.begin() + to(best), middle);
    return static_cast<int>(found - before.begin()) - 1;
}

/** The units of a line follow each other, at least one frame apart, all within [0, frames) */
void spreadOut(std::vector<int>& starts, int frames) {
    for (std::size_t i = 1; i < starts.size(); ++i) {
        starts[i] = std::max(starts[i], starts[i - 1] + 1);
    }
    int limit = frames - 1;
    for (auto start = starts.rbegin(); start != starts.rend(); ++start) {
        *start = std::min(*start, limit);
        limit = *start - 1;
    }
}

} // namespace

void settleWords(const FrameScores& scores, const Lyrics& lyrics, const std::vector<LineHint>& hints, std::vector<Span>& spans) {
    const std::vector<LinePlace> places = sungPlaces(lyrics, spans);
    int taken = 0;
    for (std::size_t i = 0; i < places.size(); ++i) {
        const LinePlace& place = places[i];
        // When the previous line was placed later, it cannot limit this one
        const int previousEnd = i > 0 ? std::max(places[i - 1].last + 1, taken) : 0;
        const int begin = std::max(place.first - kLeadFrames, std::min(previousEnd, place.first));
        int end = std::min(place.last + 1 + kTailFrames, scores.frames);
        if (i + 1 < places.size() && places[i + 1].first > place.last) {
            end = std::min(end, places[i + 1].first);
        }
        const LineChain chain(lyrics, place.line, spans);
        taken = 0;
        if (static_cast<std::size_t>(end - begin) * chain.size() > kMaxCells) {
            continue;
        }
        const LineHint* hint = hints.empty() ? nullptr : &hints[place.line];
        const auto chances = Likelihoods(scores, chain, hint, begin, end - begin).onsets();
        if (chances.empty()) {
            continue;
        }
        std::vector<int> starts(chances.size());
        std::transform(chances.begin(), chances.end(), starts.begin(), likeliestFrame);
        spreadOut(starts, end - begin);
        for (std::size_t k = 0; k < starts.size(); ++k) {
            Span& span = spans[chain.unit[k]];
            span.first = begin + starts[k];
            span.last = std::max(span.last, span.first);
        }
        taken = begin + starts.back() + 1;
    }
}

} // namespace neri::lyricalign

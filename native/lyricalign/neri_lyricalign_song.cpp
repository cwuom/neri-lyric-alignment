#include "lyricalign/neri_lyricalign_song.h"
#include "lyricalign/neri_lyricalign_words.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <functional>

namespace neri::lyricalign {
namespace {

constexpr int kFrameMs = 1000 / kScoreFramesPerSecond;

/** Lines with at least this confidence are taken outright; on the development set none of them was misplaced */
constexpr float kTrusted = 0.08f;
/** A few weaker but not bad lines in a row are not misplaced either when both neighbours are trusted */
constexpr float kPlausible = 0.03f;
constexpr int kMaxPlausibleRun = 3;

/**
 * In slurred songs even correctly placed lines score low, so compare once more with the usual level of this song.
 * Misplaced lines are mostly squeezed between their neighbours or sung at a very different speed
 */
struct MumbledLimits {
    /** Confidence at least this many times the median of the song */
    float share;
    /** The speed must lie between these two multiples of the usual speed of the song */
    float minPace;
    float maxPace;
};

/** Without line times, lines that failed are still shown at their aligned position, only not word by word; relaxing this a little does not make misplaced lines any worse */
constexpr MumbledLimits kWithoutLineTimes{0.4f, 0.55f, 2.4f};
/** With line times but no visible offset, lines that failed go back to the time in the lyrics, so replacing it needs more certainty */
constexpr MumbledLimits kAgainstLineTimes{0.6f, 0.65f, 2.0f};
constexpr float kMinMumbled = 0.02f;
constexpr int kTouchingFrames = kScoreFramesPerSecond / 10;

/** Lines that agree on one offset must lie within this width. Two unrelated songs never bring together forty percent of the lines, so there is no need to pick trusted lines first */
constexpr int kOffsetSpreadMs = 500;
constexpr int kMinOffsetVotes = 5;
constexpr double kMinOffsetShare = 0.4;

/** When a part of the audio was cut out, the offsets before and after differ; they must differ by this much and explain this many more lines to count as a cut */
constexpr int kMinJumpMs = 2000;
constexpr int kMinJumpVotes = 4;
constexpr double kMinJumpGain = 1.15;

/** When the sung time and the time in the lyrics differ by only this many frames, they confirm each other and confidence need not be high */
constexpr int kCorroboratedFrames = 2 * kScoreFramesPerSecond / 5;
constexpr float kCorroborated = 0.015f;
/** When both models put it there as well, that is two more witnesses */
constexpr float kCorroboratedByAll = 0.005f;

/** The real lyrics must fit at least this many times better than the reversed ones to count as belonging to the song */
constexpr double kSongEvidence = 1.35;

/** Two models mean the same place when their line starts are within this distance */
constexpr int kAgreedFrames = kScoreFramesPerSecond;

/** When the second unit follows the first only after this long, a sound in the intro was probably taken for the first unit */
constexpr int kDetachedFrames = 2 * kScoreFramesPerSecond;
/** How far back to search when moving the first unit up to the second; the move must not make it much worse */
constexpr int kOpeningFrames = 7 * kScoreFramesPerSecond / 10;
constexpr float kOpeningPreference = 0.2f;
constexpr float kMinOpeningConfidence = 0.005f;

/** When the model does not say whether someone sings, the held end can only be guessed: stay lit this long after the last symbol */
constexpr int kReleaseMs = 300;

/** Once "nobody sings" outweighs "someone sings" by this much in total, the unit is over and later sound is something else */
constexpr float kQuiet = 20.0f;
/** A gap this small before the next unit is invisible, close it */
constexpr int kSeamlessFrames = kScoreFramesPerSecond / 10;

struct Draft {
    std::vector<Span> spans;
    std::vector<float> confidence;
};

/** The first unit of this line that is sung; -1 when the line is not in the audio */
int firstFrame(const Lyrics& lyrics, const Draft& draft, int line) {
    const auto spans = draft.spans.begin();
    const auto end = spans + lyrics.lineEnds[line];
    const auto sung = std::find_if(spans + lyrics.firstUnit(line), end, [](const Span& span) { return span.first >= 0; });
    return sung == end ? -1 : sung->first;
}

std::vector<uint8_t> trustedLines(const std::vector<float>& confidence) {
    const int count = static_cast<int>(confidence.size());
    std::vector<uint8_t> trusted(count);
    for (int i = 0; i < count; ++i) {
        trusted[i] = confidence[i] >= kTrusted;
    }
    for (int i = 0; i < count;) {
        int end = i;
        bool plausible = true;
        while (end < count && confidence[end] < kTrusted) {
            plausible = plausible && confidence[end] >= kPlausible;
            ++end;
        }
        if (plausible && i > 0 && end < count && end - i <= kMaxPlausibleRun) {
            std::fill(trusted.begin() + i, trusted.begin() + end, 1);
        }
        i = std::max(end, i + 1);
    }
    return trusted;
}

float median(std::vector<float> values) {
    const auto middle = values.begin() + static_cast<std::ptrdiff_t>(values.size() / 2);
    std::nth_element(values.begin(), middle, values.end());
    return *middle;
}

/** First and last sung frame of a line, and the average number of frames per symbol */
struct LineShape {
    int line;
    int first;
    int last;
    float pace;
};

/** The lines that are in the audio */
std::vector<LineShape> sungLines(const Lyrics& lyrics, const Draft& draft) {
    std::vector<LineShape> sung;
    for (int line = 0; line < lyrics.lines(); ++line) {
        const int first = firstFrame(lyrics, draft, line);
        if (first < 0) {
            continue;
        }
        int last = first;
        for (int unit = lyrics.firstUnit(line); unit < lyrics.lineEnds[line]; ++unit) {
            last = std::max(last, draft.spans[unit].last);
        }
        sung.push_back({line, first, last, static_cast<float>(last - first + 1) / static_cast<float>(lyrics.symbolCount(line))});
    }
    return sung;
}

/** Without line times to check against, also trust lines with a modest score in a plausible place */
void trustMumbledLines(const Lyrics& lyrics, const Draft& draft, const MumbledLimits& limits, std::vector<uint8_t>& trusted) {
    const std::vector<LineShape> sung = sungLines(lyrics, draft);
    const float usual = median(draft.confidence);
    const float enough = std::max(kMinMumbled, limits.share * usual);
    std::vector<float> paces;
    for (const LineShape& shape : sung) {
        if (draft.confidence[shape.line] >= usual) {
            paces.push_back(shape.pace);
        }
    }
    if (paces.empty()) {
        return;
    }
    const float pace = median(paces);
    const auto touches = [&](std::size_t i) {
        return i > 0 && i < sung.size() && sung[i].first - sung[i - 1].last <= kTouchingFrames;
    };
    for (std::size_t i = 0; i < sung.size(); ++i) {
        const bool steady = sung[i].pace >= limits.minPace * pace && sung[i].pace <= limits.maxPace * pace;
        const bool squeezed = touches(i) && touches(i + 1);
        if (draft.confidence[sung[i].line] >= enough && steady && !squeezed) {
            trusted[sung[i].line] = 1;
        }
    }
}

/** When the first unit of a line is too far from the rest, try to move it up to the second */
void attachOpening(const FrameScores& scores, const Lyrics& lyrics, int line, std::vector<Span>& spans) {
    const int unit = lyrics.firstUnit(line);
    if (unit + 1 >= lyrics.lineEnds[line] || spans[unit].first < 0 ||
        spans[unit + 1].first - spans[unit].first < kDetachedFrames) {
        return;
    }
    const auto symbols = lyrics.symbols.begin();
    const std::vector<int> opening(symbols + lyrics.firstSymbol(unit), symbols + lyrics.unitEnds[unit]);
    const int count = static_cast<int>(opening.size());
    const Lyrics alone{opening, {count}, {1}, {}};
    const int end = spans[unit + 1].first;
    std::vector<Span> moved(1);
    if (!alignLines(scores, alone, std::max(end - kOpeningFrames, 0), end, {}, moved)) {
        return;
    }
    const float there = lineConfidence(alone, 0, moved);
    if (there >= kMinOpeningConfidence && there >= kOpeningPreference * lineConfidence(alone, 0, {spans[unit]})) {
        spans[unit] = moved[0];
    }
}

/** Align the whole song at once */
Draft alignSong(const FrameScores& scores, const Lyrics& lyrics, const LineRules& rules) {
    Draft draft{std::vector<Span>(lyrics.units()), std::vector<float>(lyrics.lines(), 0.0f)};
    if (alignLines(scores, lyrics, 0, scores.frames, rules, draft.spans)) {
        for (int line = 0; line < lyrics.lines(); ++line) {
            attachOpening(scores, lyrics, line, draft.spans);
            draft.confidence[line] = lineConfidence(lyrics, line, draft.spans);
        }
    }
    return draft;
}

/** How well each symbol of the lyrics matches its loudest moment within its unit, averaged, whatever the order */
double resemblance(const FrameScores& scores, const Lyrics& lyrics, const std::vector<Span>& spans) {
    double sum = 0.0;
    int count = 0;
    for (int unit = 0; unit < lyrics.units(); ++unit) {
        for (int i = lyrics.firstSymbol(unit); i < lyrics.unitEnds[unit] && !lyrics.aside(unit); ++i, ++count) {
            float best = kLowestLogProbability;
            for (int frame = std::max(spans[unit].first, 0); frame <= spans[unit].last; ++frame) {
                best = std::max(best, scores.at(frame, lyrics.symbols[i]));
            }
            sum += best;
        }
    }
    return sum / count;
}

Lyrics reversed(const Lyrics& lyrics) {
    const auto flip = [](const std::vector<int>& ends) {
        std::vector<int> flipped;
        for (std::size_t i = ends.size() - 1; i > 0; --i) {
            flipped.push_back(ends.back() - ends[i - 1]);
        }
        flipped.push_back(ends.back());
        return flipped;
    };
    return {
        {lyrics.symbols.rbegin(), lyrics.symbols.rend()},
        flip(lyrics.unitEnds),
        flip(lyrics.lineEnds),
        {lyrics.asides.rbegin(), lyrics.asides.rend()}
    };
}

/**
 * Do these lyrics belong to this song
 *
 * Confidence varies a lot with singer and recording, so on its own it cannot tell "wrong lyrics" from "hard song". Align the same lyrics once more backwards:
 * the same sounds and the same length, but certainly not what is sung; the real lyrics must fit clearly better
 */
bool belongsToSong(const FrameScores& scores, const Lyrics& lyrics) {
    // Neither may skip whole lines: reversed lyrics that could keep a few chosen lines would look plausible too
    const Lyrics backwards = reversed(lyrics);
    const double evidence = resemblance(scores, lyrics, alignSong(scores, lyrics, {}).spans) -
        resemblance(scores, backwards, alignSong(scores, backwards, {}).spans);
    return evidence >= std::log(kSongEvidence);
}

struct OffsetVote {
    int offsetMs = 0;
    int votes = 0;

    bool convincing(int lines) const { return votes >= std::max<double>(kMinOffsetVotes, kMinOffsetShare * lines); }
};

/** Sung time of a line minus the time in the lyrics */
struct LineShift {
    int line;
    int ms;
};

/** Find the densest stretch in [firstLine, endLine) and take its median */
OffsetVote densest(const std::vector<LineShift>& shifts, int firstLine, int endLine) {
    std::vector<int> sorted;
    for (const LineShift& shift : shifts) {
        if (shift.line >= firstLine && shift.line < endLine) {
            sorted.push_back(shift.ms);
        }
    }
    std::sort(sorted.begin(), sorted.end());
    std::size_t bestStart = 0;
    std::size_t bestCount = 0;
    for (std::size_t start = 0, end = 0; start < sorted.size(); ++start) {
        while (end < sorted.size() && sorted[end] - sorted[start] <= kOffsetSpreadMs) {
            ++end;
        }
        if (end - start > bestCount) {
            bestCount = end - start;
            bestStart = start;
        }
    }
    return {bestCount == 0 ? 0 : sorted[bestStart + bestCount / 2], static_cast<int>(bestCount)};
}

/** How much to add to the lyric time to get the sung time. When the audio has a cut, it differs before and after */
struct SongOffset {
    int beforeMs;
    int afterMs;
    /** the one most lines use */
    int mainMs;
};

/**
 * Every line votes with (sung time - lyric time) for the overall offset; empty when no pattern is found
 * When the audio lacks a part of the lyrics, one offset only fits half of it; look for the break and use one before and one after
 */
std::optional<SongOffset> voteOffset(const Lyrics& lyrics, const Draft& draft, const std::vector<int>& lineStartMs) {
    const int lines = lyrics.lines();
    std::vector<LineShift> shifts;
    for (const LineShape& shape : sungLines(lyrics, draft)) {
        shifts.push_back({shape.line, shape.first * kFrameMs - lineStartMs[shape.line]});
    }
    const OffsetVote whole = densest(shifts, 0, lines);
    const int needed = std::max(whole.votes + kMinJumpVotes, static_cast<int>(std::ceil(kMinJumpGain * whole.votes)));
    int bestVotes = needed - 1;
    std::optional<SongOffset> offset;
    if (whole.convincing(lines)) {
        offset = {whole.offsetMs, whole.offsetMs, whole.offsetMs};
    }
    // When one offset already fits almost every line, two parts cannot add this many
    const int lastCut = needed <= lines ? lines - kMinOffsetVotes : 0;
    for (int cut = kMinOffsetVotes; cut <= lastCut; ++cut) {
        const OffsetVote before = densest(shifts, 0, cut);
        const OffsetVote after = densest(shifts, cut, lines);
        const bool jumped = before.convincing(cut) && after.convincing(lines - cut) &&
            std::abs(before.offsetMs - after.offsetMs) >= kMinJumpMs;
        if (jumped && before.votes + after.votes > bestVotes) {
            bestVotes = before.votes + after.votes;
            offset = {before.offsetMs, after.offsetMs, (before.votes >= after.votes ? before : after).offsetMs};
        }
    }
    return offset;
}

/**
 * Corrected line times as hints. Lines near the break could be on either side, and the times in the lyrics may be wrong anyway,
 * so every line gets both times and the sound decides
 */
std::vector<LineHint> hintsFrom(const std::vector<int>& lineStartMs, const SongOffset& offset) {
    std::vector<LineHint> hints;
    for (const int start : lineStartMs) {
        hints.push_back({(start + offset.beforeMs) / kFrameMs, (start + offset.afterMs) / kFrameMs});
    }
    return hints;
}

/**
 * Check against the times in the lyrics: a line that agrees may be sung indistinctly and still be trusted; one that disagrees claims the lyrics are wrong, which every model has to confirm
 * agreed says for every line whether all models put it where draft does; empty with a single model
 */
void checkAgainstLineTimes(
    const Lyrics& lyrics,
    const Draft& draft,
    const std::vector<LineHint>& hints,
    const std::vector<uint8_t>& agreed,
    std::vector<uint8_t>& trusted
) {
    for (const LineShape& shape : sungLines(lyrics, draft)) {
        const bool corroborated = hints[shape.line].distance(shape.first) <= kCorroboratedFrames;
        const bool disputed = !agreed.empty() && !agreed[shape.line];
        const float enough = agreed.empty() || disputed ? kCorroborated : kCorroboratedByAll;
        if (corroborated && draft.confidence[shape.line] >= enough) {
            trusted[shape.line] = 1;
        } else if (!corroborated && disputed) {
            trusted[shape.line] = 0;
        }
    }
}

/** Trusted lines must go forward one after the other; a wrong order means something is misplaced, and a line only stays when it is more trusted than every line it conflicts with */
void dropMisordered(const Lyrics& lyrics, const Draft& draft, std::vector<uint8_t>& trusted) {
    std::vector<int> kept;
    for (int line = 0; line < lyrics.lines(); ++line) {
        if (!trusted[line]) {
            continue;
        }
        const int start = firstFrame(lyrics, draft, line);
        const auto conflicts = std::find_if(kept.begin(), kept.end(), [&](int other) {
            return firstFrame(lyrics, draft, other) > start;
        });
        const bool convincing = std::all_of(conflicts, kept.end(), [&](int other) {
            return draft.confidence[other] <= draft.confidence[line];
        });
        if (!convincing) {
            trusted[line] = 0;
            continue;
        }
        std::for_each(conflicts, kept.end(), [&](int other) { trusted[other] = 0; });
        kept.erase(conflicts, kept.end());
        kept.push_back(line);
    }
}

/** Where the first regular unit of this line starts; fillers may not be sung, and two models would disagree on them */
int openingFrame(const Lyrics& lyrics, const Draft& draft, int line) {
    int unit = lyrics.firstUnit(line);
    while (lyrics.aside(unit)) {
        ++unit;
    }
    return draft.spans[unit].first;
}

/** 1 only where every model, placing the lyrics by itself, puts the line where draft does; 0 when one puts it elsewhere or says it is not in the audio. Empty when there are no models to ask */
std::vector<uint8_t> agreedLines(
    const std::vector<const FrameScores*>& listeners,
    const Lyrics& lyrics,
    const LineRules& rules,
    const Draft& draft
) {
    std::vector<uint8_t> agreed(listeners.empty() ? 0 : lyrics.lines(), 1);
    for (const FrameScores* alone : listeners) {
        const Draft other = alignSong(*alone, lyrics, rules);
        for (int line = 0; line < lyrics.lines(); ++line) {
            const int there = openingFrame(lyrics, other, line);
            if (there < 0 || std::abs(openingFrame(lyrics, draft, line) - there) > kAgreedFrames) {
                agreed[line] = 0;
            }
        }
    }
    return agreed;
}

/** Which lines are trusted when the lyrics have no line times, or when the difference to the sound is unclear */
std::vector<uint8_t> trustedByVoice(const FrameScores& scores, const Lyrics& lyrics, const Draft& draft, const MumbledLimits& limits) {
    if (!belongsToSong(scores, lyrics)) {
        return std::vector<uint8_t>(lyrics.lines(), 0);
    }
    std::vector<uint8_t> trusted = trustedLines(draft.confidence);
    trustMumbledLines(lyrics, draft, limits, trusted);
    return trusted;
}

/** The average of two probabilities, still stored as logarithms */
std::vector<uint16_t> averagedScores(const FrameScores& first, const FrameScores& second) {
    // How far the average lies below the larger one depends only on their difference, and is at most a half
    constexpr int kFarApart = static_cast<int>(10.0f / kScoreStep);
    std::vector<uint16_t> lower(kFarApart + 1);
    for (int apart = 0; apart <= kFarApart; ++apart) {
        const float share = 0.5f * (1.0f + std::exp(-kScoreStep * static_cast<float>(apart)));
        lower[apart] = static_cast<uint16_t>(std::lround(-std::log(share) / kScoreStep));
    }
    std::vector<uint16_t> mean(static_cast<std::size_t>(first.frames) * first.symbols);
    for (std::size_t i = 0; i < mean.size(); ++i) {
        const auto [likely, unlikely] = std::minmax(first.values[i], second.values[i]);
        mean[i] = static_cast<uint16_t>(std::min(likely + lower[std::min(unlikely - likely, kFarApart)], 65535));
    }
    return mean;
}

std::vector<float> averagedVoicing(const FrameScores& first, const FrameScores& second) {
    if (first.voicing == nullptr || second.voicing == nullptr) {
        return {};
    }
    std::vector<float> mean(first.frames);
    std::transform(first.voicing, first.voicing + first.frames, second.voicing, mean.begin(), [](float a, float b) { return (a + b) / 2; });
    return mean;
}

/** A skipped filler is attached to the unit before it, one at the start of a line lights up with the first sung unit; one at the end must not go past lineLimit */
void placeSkippedAsides(const Lyrics& lyrics, const Draft& draft, int line, int lineLimit, SongTiming& timing) {
    const int first = lyrics.firstUnit(line);
    const int end = lyrics.lineEnds[line];
    for (int unit = first; unit < end; ++unit) {
        if (draft.spans[unit].first >= 0) {
            continue;
        }
        int sung = unit;
        while (sung < end && draft.spans[sung].first < 0) {
            ++sung;
        }
        const int limit = sung < end ? timing.startMs[sung] : std::min(timing.endMs[unit - 1] + kReleaseMs, lineLimit);
        const int start = unit > first ? std::min(timing.endMs[unit - 1], limit) : limit;
        timing.startMs[unit] = start;
        timing.endMs[unit] = std::max(std::min(start + kReleaseMs, limit), start + kFrameMs);
    }
}

/**
 * Listens forward from the start of a unit and returns the frame where it is over, at most nextFrame
 *
 * Takes the moment for which "someone sings before, nobody after" makes the most sense, so brief dips do not cut a held note short.
 * The last symbol is sometimes aligned to another sound seconds later: if there was silence before it, it does not count; if not, the unit lasts at least until it
 */
int lastVoicedFrame(const float* voicing, const Span& span, int nextFrame) {
    float total = 0.0f;
    float best = 0.0f;
    int end = span.first;
    for (int frame = span.first; frame < nextFrame && best - total <= kQuiet; ++frame) {
        total += voicing[frame];
        if (total > best || frame == span.last) {
            best = total;
            end = frame + 1;
        }
    }
    return nextFrame - end < kSeamlessFrames ? nextFrame : end;
}

int endFrame(const FrameScores& scores, const Span& span, int nextFrame) {
    const int end = scores.voicing != nullptr ?
        lastVoicedFrame(scores.voicing, span, nextFrame) :
        std::min(span.last + 1 + kReleaseMs / kFrameMs, nextFrame);
    return std::max(end, span.first + 1);
}

/** Once the next line really comes later, nothing may be held past it, accurate or not; lines in the wrong order do not count */
int lineLimit(const Lyrics& lyrics, const Draft& draft, int line, int trustedStartMs, int followingStartMs) {
    const auto units = draft.spans.begin();
    const auto last = std::max_element(units + lyrics.firstUnit(line), units + lyrics.lineEnds[line], [](const Span& a, const Span& b) {
        return a.first < b.first;
    });
    return followingStartMs > last->first * kFrameMs ? std::min(trustedStartMs, followingStartMs) : trustedStartMs;
}

void writeTimes(const FrameScores& scores, const Lyrics& lyrics, const Draft& draft, SongTiming& timing) {
    timing.startMs.assign(lyrics.units(), -1);
    timing.endMs.assign(lyrics.units(), -1);
    int trustedStart = scores.frames * kFrameMs;
    int followingStart = trustedStart;
    for (int line = lyrics.lines() - 1; line >= 0; --line) {
        if (firstFrame(lyrics, draft, line) < 0) {
            continue;
        }
        const int first = lyrics.firstUnit(line);
        const int limit = lineLimit(lyrics, draft, line, trustedStart, followingStart);
        int next = limit;
        for (int unit = lyrics.lineEnds[line] - 1; unit >= first; --unit) {
            const Span& span = draft.spans[unit];
            if (span.first < 0) {
                continue;
            }
            timing.startMs[unit] = span.first * kFrameMs;
            timing.endMs[unit] = endFrame(scores, span, next / kFrameMs) * kFrameMs;
            next = timing.startMs[unit];
        }
        placeSkippedAsides(lyrics, draft, line, limit, timing);
        followingStart = timing.startMs[first];
        if (timing.trusted[line]) {
            trustedStart = followingStart;
        }
    }
}

/** listeners are the models that heard the song and scores their average; with one model listeners is empty */
SongTiming timeHeard(
    const FrameScores& scores,
    const std::vector<const FrameScores*>& listeners,
    const Lyrics& lyrics,
    const std::vector<int>& lineStartMs
) {
    SongTiming timing;
    LineRules rules{true, {}};
    Draft draft = alignSong(scores, lyrics, rules);
    const bool timed = static_cast<int>(lineStartMs.size()) == lyrics.lines();
    const std::optional<SongOffset> offset = timed ? voteOffset(lyrics, draft, lineStartMs) : std::nullopt;
    if (offset.has_value()) {
        timing.offsetMs = offset->mainMs;
        rules.hints = hintsFrom(lineStartMs, *offset);
        draft = alignSong(scores, lyrics, rules);
    }
    const std::vector<uint8_t> agreed = agreedLines(listeners, lyrics, rules, draft);
    if (offset.has_value()) {
        // Forty percent of the lines match the times in the lyrics, so there is no need to doubt the lyrics any more
        timing.trusted = trustedLines(draft.confidence);
        checkAgainstLineTimes(lyrics, draft, rules.hints, agreed, timing.trusted);
    } else {
        timing.trusted = trustedByVoice(scores, lyrics, draft, timed ? kAgainstLineTimes : kWithoutLineTimes);
        std::transform(agreed.begin(), agreed.end(), timing.trusted.begin(), timing.trusted.begin(), std::bit_and<>());
    }
    dropMisordered(lyrics, draft, timing.trusted);
    settleWords(scores, lyrics, rules.hints, draft.spans);
    writeTimes(scores, lyrics, draft, timing);
    timing.confidence = std::move(draft.confidence);
    return timing;
}

} // namespace

void packScores(const float* scores, int frames, int symbols, int stride, uint16_t* packed) {
    constexpr float kLargest = 65535.0f;
    for (int frame = 0; frame < frames; ++frame) {
        const float* row = scores + static_cast<std::size_t>(frame) * stride;
        uint16_t* out = packed + static_cast<std::size_t>(frame) * symbols;
        const float top = *std::max_element(row, row + symbols);
        float sum = 0.0f;
        for (int symbol = 0; symbol < symbols; ++symbol) {
            sum += std::exp(row[symbol] - top);
        }
        const float total = top + std::log(sum);
        for (int symbol = 0; symbol < symbols; ++symbol) {
            // not-a-number also counts as least likely
            const float steps = (total - row[symbol]) / kScoreStep + 0.5f;
            out[symbol] = static_cast<uint16_t>(steps < kLargest ? std::max(steps, 0.0f) : kLargest);
        }
    }
}

SongTiming timeSong(const FrameScores& scores, const Lyrics& lyrics, const std::vector<int>& lineStartMs) {
    return timeHeard(scores, {}, lyrics, lineStartMs);
}

SongTiming timeSongTwice(
    const FrameScores& first,
    const FrameScores& second,
    const Lyrics& lyrics,
    const std::vector<int>& lineStartMs
) {
    const std::vector<uint16_t> values = averagedScores(first, second);
    const std::vector<float> voicing = averagedVoicing(first, second);
    const FrameScores both{values.data(), first.frames, first.symbols, voicing.empty() ? nullptr : voicing.data()};
    return timeHeard(both, {&first, &second}, lyrics, lineStartMs);
}

} // namespace neri::lyricalign

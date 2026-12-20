#pragma once

#include "lyricalign/neri_lyricalign_ctc.h"

#include <cstdint>
#include <optional>
#include <vector>

namespace neri::lyricalign {

constexpr int kScoreFramesPerSecond = 50;

struct SongTiming {
    /** Start and end of every unit in milliseconds; -1 when the line is not in the audio */
    std::vector<int> startMs;
    std::vector<int> endMs;
    /** Confidence of every line, 0 to 1 */
    std::vector<float> confidence;
    /** Which lines are accurate enough to be shown word by word; all 0 when the lyrics do not belong to this song */
    std::vector<uint8_t> trusted;
    /** How many milliseconds to add to the line times of the lyrics to get the sung times; when it changes within the song, the value used by more lines; empty without line times or when no pattern is found */
    std::optional<int> offsetMs;
};

/** Turns the raw model output into the format FrameScores uses; every `stride` numbers of scores are one frame, the first `symbols` of them are the pronunciation symbols */
void packScores(const float* scores, int frames, int symbols, int stride, uint16_t* packed);

/**
 * Times every unit of a whole song
 *
 * lineStartMs are the line times that come with the lyrics, empty when there are none. They are often shifted as a whole and a few are simply wrong, so the song is first aligned without them
 * to find the overall offset; when a part of the audio was cut out, one offset before and one after. Then the song is aligned again with the corrected line times as hints: being far away costs points, up to a limit,
 * so a wrong time cannot beat a sound that is clearly heard. Lines missing from the audio are skipped whole.
 * Without line times as a witness, the lyrics played backwards serve as the control that shows whether these lyrics belong to this song at all
 */
SongTiming timeSong(const FrameScores& scores, const Lyrics& lyrics, const std::vector<int>& lineStartMs);

/**
 * Two models have heard the same song; everything else is as in timeSong
 *
 * Placement follows the average of both opinions. A model that misplaces a line is often quite sure of it, but another model rarely makes the same mistake in the same place,
 * so a line without line times to vouch for it is trusted only when both models on their own put it there too.
 * With line times, a line that agrees with them may be sung more indistinctly and still be trusted; when it disagrees, both models have to say so before the lyrics count as wrong
 */
SongTiming timeSongTwice(
    const FrameScores& first,
    const FrameScores& second,
    const Lyrics& lyrics,
    const std::vector<int>& lineStartMs
);

} // namespace neri::lyricalign

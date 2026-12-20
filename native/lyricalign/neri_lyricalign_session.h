#pragma once

#include "lyricalign/neri_lyricalign_mel.h"
#include "lyricalign/neri_lyricalign_song.h"

#include <algorithm>
#include <memory>
#include <vector>

namespace neri::lyricalign {

/** The model outputs one frame every 20 ms, a window is 20 seconds */
constexpr int kWindowScoreFrames = 20 * kScoreFramesPerSecond;
constexpr int kContextScoreFrames = 2 * kScoreFramesPerSecond;
constexpr int kCoreScoreFrames = kWindowScoreFrames - 2 * kContextScoreFrames;

/**
 * The whole way from audio to frame probabilities for one song; only one thread may use it at a time
 *
 * First feed all audio in order, then read the input and hand back the model output window by window; when two models check each other, one listens to the whole song before the next.
 * Used audio is freed along the way and only probabilities remain; the same song can be aligned again at once with other lyrics
 */
class SongSession {
public:
    explicit SongSession(int sourceRate);

    bool valid() const { return recorder_ != nullptr && recorder_->valid(); }

    void push(const float* mono, int count);

    /** All audio has arrived; returns how many windows each model has to run. listeners is how many models will listen, at least one */
    int finishAudio(int listeners);

    /** Writes kMelBands * kWindowMelFrames numbers; a window the last model has handed back cannot be read again */
    bool readWindow(int index, float* out) const;

    /**
     * Takes the output of model `listener` for one window; must be given in order, starting at 0
     * values holds kWindowScoreFrames frames with scores for `symbols` symbols each; when voiced, one more number follows, whether someone sings
     */
    bool storeScores(int listener, int index, const float* values, int symbols, bool voiced);

    /** Every model has listened to all windows */
    bool ready() const { return windows_ > 0 && stored_ == windows_ * listeners(); }

    int listeners() const { return static_cast<int>(heard_.size()); }

    FrameScores scores(int listener) const;

private:
    struct Heard {
        std::vector<uint16_t> scores;
        std::vector<float> voicing;
    };

    /** How many windows the last model has finished; nobody needs their audio any more */
    int finishedWindows() const { return std::max(stored_ - windows_ * (listeners() - 1), 0); }

    std::unique_ptr<MelRecorder> recorder_;
    std::vector<Heard> heard_;
    int symbols_ = 0;
    int windows_ = 0;
    /** All models together */
    int stored_ = 0;
    int frames_ = 0;
};

} // namespace neri::lyricalign

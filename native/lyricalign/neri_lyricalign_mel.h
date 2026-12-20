#pragma once

#include "lyricalign/neri_lyricalign_resampler.h"
#include "vocalsep/neri_vocalsep_fft.h"

#include <array>
#include <cstdint>
#include <vector>

namespace neri::lyricalign {

constexpr int kMelBands = 80;
constexpr int kMelFramesPerSecond = 100;
/** The model looks at 20 seconds at a time; 2 seconds on each side are context only and the middle 16 seconds are kept */
constexpr int kWindowMelFrames = 20 * kMelFramesPerSecond;
constexpr int kContextMelFrames = 2 * kMelFramesPerSecond;
constexpr int kCoreMelFrames = kWindowMelFrames - 2 * kContextMelFrames;

/**
 * Computes the mel spectrogram while audio arrives and hands out the model input window by window afterwards
 *
 * Stores only the log energy of 80 bands per frame, not the waveform. Loudness is normalised over the whole song and known only at the end;
 * scaling the waveform adds a constant to the log energy, so it is added when a window is read
 */
class MelRecorder {
public:
    explicit MelRecorder(int sourceRate);

    bool valid() const { return resampler_.valid(); }

    void push(const float* mono, int count);
    void finish();

    /** Number of samples at 16 kHz, exact only after the end */
    int64_t samples() const { return samples_; }
    int windowCount() const;

    /** Writes kMelBands * kWindowMelFrames numbers ordered [band][frame]; outside the song counts as silence */
    void window(int index, float* out) const;

    /** Frees what only windows before `index` need */
    void releaseBefore(int index);

private:
    static constexpr int kFftSize = 512;
    static constexpr int kHop = kSampleRate / kMelFramesPerSecond;
    static constexpr int kWindow = 400;
    static constexpr int kBlockFrames = 1024;

    struct Band {
        int firstBin = 0;
        int firstWeight = 0;
        int count = 0;
    };

    void absorb(const float* resampled, size_t count);
    void analyzeFrame(const float* samples);
    const uint16_t* frame(int64_t index) const;

    Resampler resampler_;
    vocalsep::RealFft fft_;
    std::array<float, kWindow> hann_{};
    std::array<Band, kMelBands> bands_{};
    std::vector<float> weights_;
    std::vector<float> resampled_;
    std::vector<float> pending_;
    /** A block holds kBlockFrames frames; a freed one is empty */
    std::vector<std::vector<uint16_t>> blocks_;
    int64_t frames_ = 0;
    int64_t samples_ = 0;
    double energy_ = 0.0;
};

} // namespace neri::lyricalign

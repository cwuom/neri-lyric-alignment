#pragma once

#include <cstdint>
#include <vector>

namespace neri::lyricalign {

constexpr int kSampleRate = 16000;

/** Converts mono audio of any sample rate to 16 kHz as it arrives; the result does not depend on how it is divided */
class Resampler {
public:
    /** valid() is false when the rate is not between 8 kHz and 768 kHz */
    explicit Resampler(int sourceRate);

    bool valid() const { return up_ > 0; }

    /** Converted samples are appended to out */
    void push(const float* input, int count, std::vector<float>& out);

    /** End of input: takes the tail that is still in the filter */
    void flush(std::vector<float>& out);

private:
    void drain(std::vector<float>& out, int64_t limit);

    int up_ = 0;
    int down_ = 0;
    int phases_ = 0;
    int taps_ = 0;
    std::vector<float> table_;
    std::vector<float> pending_;
    /** Position of the first sample of pending_ in the whole input; the silence put in front counts as negative */
    int64_t base_ = 0;
    int64_t received_ = 0;
    int64_t produced_ = 0;
};

} // namespace neri::lyricalign

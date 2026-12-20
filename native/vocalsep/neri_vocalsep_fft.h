#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace neri::vocalsep {

/**
 * Real FFT of length 2^k or 35 * 2^k, built on a complex FFT of half the length
 * 35 / 32 and 48 / 44.1 differ by only 0.5%: with 35 * 2^k points at 48 kHz the bins line up with 2^k points at 44.1 kHz
 * Every instance has its own work area; one instance must not be used by several threads at once
 */
class RealFft {
public:
    /** size must be 2^k of at least 16 or 35 * 2^k of at least 280, otherwise valid() is false */
    explicit RealFft(int size);

    bool valid() const { return valid_; }
    int size() const { return size_; }

    /** in[size] -> re/im[size / 2 + 1], not normalised */
    void forward(const float* in, float* re, float* im);

    /** re/im[size / 2 + 1] -> out[size], the result includes 1 / size */
    void inverse(const float* re, const float* im, float* out);

private:
    void transform();

    template <int Radix>
    void oddStage(int len, const float* cosTable, const float* sinTable);

    int size_ = 0;
    int half_ = 0;
    bool valid_ = false;
    /** First radix-5 and radix-7 steps bring the length down to a power of 2; both are 1 when it already is one */
    std::array<int, 2> oddRadix_{1, 1};
    int binaryLen_ = 0;
    std::vector<float> oddCos_;
    std::vector<float> oddSin_;
    std::vector<float> stageCos_;
    std::vector<float> stageSin_;
    std::vector<float> postCos_;
    std::vector<float> postSin_;
    std::vector<uint32_t> reversed_;
    std::vector<float> workRe_;
    std::vector<float> workIm_;
};

} // namespace neri::vocalsep

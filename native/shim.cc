// Wraps the native code of NeriPlayer in a C interface for nla/app.py and tests/.
#include "lyricalign/neri_lyricalign_mel.h"
#include "lyricalign/neri_lyricalign_pron.h"
#include "lyricalign/neri_lyricalign_song.h"

#include <algorithm>
#include <utility>

using namespace neri::lyricalign;

/** fillers in brackets; set once, applies only to the next alignment on the same thread */
static thread_local std::vector<uint8_t> nextAsides;

extern "C" void app_asides(const uint8_t* flags, int units) {
    nextAsides.assign(flags, flags + units);
}

extern "C" int app_pron(const uint8_t* data, size_t size, const char16_t* text, int length, const int* ends, int units, int language, int* out) {
    const PronunciationTable table(data, size);
    if (!table.valid()) return -1;
    int k = 0;
    for (const auto& unit : table.read({text, size_t(length)}, {ends, ends + units}, Language(language))) {
        out[k++] = int(unit.size());
        for (const int symbol : unit) out[k++] = symbol;
    }
    return k;
}

extern "C" void app_align(const float* scores, int frames, int symbols, const int* phones, int n, const int* unitEnds, int units, const int* lineEnds, int lines,
                          const int* starts, const float* voicing, int* startMs, int* endMs, float* confidence, int* trusted, int* offset) {
    const Lyrics lyrics{{phones, phones + n}, {unitEnds, unitEnds + units}, {lineEnds, lineEnds + lines}, std::exchange(nextAsides, {})};
    std::vector<uint16_t> packed(size_t(frames) * symbols);
    packScores(scores, frames, symbols, symbols, packed.data());
    const auto timing = timeSong({packed.data(), frames, symbols, voicing}, lyrics, starts ? std::vector<int>(starts, starts + lines) : std::vector<int>());
    std::copy(timing.startMs.begin(), timing.startMs.end(), startMs);
    std::copy(timing.endMs.begin(), timing.endMs.end(), endMs);
    std::copy(timing.confidence.begin(), timing.confidence.end(), confidence);
    std::copy(timing.trusted.begin(), timing.trusted.end(), trusted);
    *offset = timing.offsetMs.value_or(-1000000);
}

/** both models heard the song; starts are the line times written in the lyrics, null when there are none */
extern "C" void app_align_twice(const float* first, const float* second, int frames, int symbols, const int* phones, int n, const int* unitEnds, int units, const int* lineEnds, int lines,
                                const int* starts, const float* firstVoicing, const float* secondVoicing, int* startMs, int* endMs, float* confidence, int* trusted, int* offset) {
    const Lyrics lyrics{{phones, phones + n}, {unitEnds, unitEnds + units}, {lineEnds, lineEnds + lines}, std::exchange(nextAsides, {})};
    std::vector<uint16_t> a(size_t(frames) * symbols), b(a.size());
    packScores(first, frames, symbols, symbols, a.data());
    packScores(second, frames, symbols, symbols, b.data());
    const auto timing = timeSongTwice({a.data(), frames, symbols, firstVoicing}, {b.data(), frames, symbols, secondVoicing}, lyrics, starts ? std::vector<int>(starts, starts + lines) : std::vector<int>());
    std::copy(timing.startMs.begin(), timing.startMs.end(), startMs);
    std::copy(timing.endMs.begin(), timing.endMs.end(), endMs);
    std::copy(timing.confidence.begin(), timing.confidence.end(), confidence);
    std::copy(timing.trusted.begin(), timing.trusted.end(), trusted);
    *offset = timing.offsetMs.value_or(-1000000);
}

extern "C" int app_mel(const float* mono, int count, int rate, int step, int index, float* out, int64_t* samples) {
    MelRecorder recorder(rate);
    if (!recorder.valid()) return -1;
    for (int i = 0; i < count; i += step) recorder.push(mono + i, std::min(step, count - i));
    recorder.finish();
    *samples = recorder.samples();
    if (index < recorder.windowCount()) recorder.window(index, out);
    return recorder.windowCount();
}

extern "C" int app_resample(const float* mono, int count, int rate, int step, float* out) {
    Resampler resampler(rate);
    std::vector<float> all;
    for (int i = 0; i < count; i += step) resampler.push(mono + i, std::min(step, count - i), all);
    resampler.flush(all);
    std::copy(all.begin(), all.end(), out);
    return int(all.size());
}

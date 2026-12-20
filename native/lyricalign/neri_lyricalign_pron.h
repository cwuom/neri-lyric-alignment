#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace neri::lyricalign {

enum class Language { kMandarin = 0, kEnglish = 1, kJapanese = 2, kCantonese = 3 };

/** A small piece of the data file, does not own memory */
struct Bytes {
    const uint8_t* data = nullptr;
    std::size_t size = 0;

    const uint8_t* begin() const { return data; }
    const uint8_t* end() const { return data + size; }
    uint8_t operator[](std::size_t index) const { return data[index]; }
};

/**
 * Looks up lyrics as the pronunciation symbols the model knows
 *
 * Searches the content of the data file directly without expanding it, so a mapped file can be used at once;
 * the memory must stay valid as long as the object exists
 */
class PronunciationTable {
public:
    /** valid() is false when the content is wrong */
    PronunciationTable(const uint8_t* data, std::size_t size);

    bool valid() const { return valid_; }

    /**
     * Looks up one line. unitEnds[i] is where unit i ends in text; a space belongs to the unit before it
     * Returns the symbol ids of every unit; punctuation and unreadable characters are empty
     * language decides how Chinese characters are read. English words are read in every language, digits are read in English except for Japanese 2人 and 6畳; without Cantonese in the data file, characters to be read in Cantonese stay empty
     */
    std::vector<std::vector<int>> read(
        std::u16string_view text,
        const std::vector<int>& unitEnds,
        Language language
    ) const;

private:
    struct Reading {
        int length;
        Bytes kana;
    };

    struct Spelling {
        std::string_view letters;
        Bytes symbols;
    };

    /** The default reading of every Chinese character */
    struct Hanzi {
        std::vector<Bytes> syllables;
        const uint8_t* index = nullptr;

        /** Characters without a reading are empty */
        Bytes read(char16_t character) const;
    };

    using UnitSymbols = std::vector<std::vector<int>>;

    bool loadCantonese(Bytes section);
    int findCantoneseWord(std::u16string_view word) const;

    void readHanzi(std::u16string_view text, const std::vector<int>& owner, UnitSymbols& out) const;
    void readCantonese(std::u16string_view text, const std::vector<int>& owner, UnitSymbols& out) const;
    std::u16string readJapaneseLine(std::u16string_view text, const std::vector<int>& owner, UnitSymbols& out) const;
    void readJapanese(std::u16string_view text, const std::vector<int>& owner, UnitSymbols& out) const;
    void readWords(std::u16string_view text, const std::vector<int>& owner, UnitSymbols& out) const;

    std::size_t readKanjiRun(
        std::u16string_view text,
        std::size_t start,
        const std::vector<int>& owner,
        std::vector<std::vector<uint8_t>>& kana
    ) const;
    static std::vector<uint8_t> inflectionAt(std::u16string_view text, std::size_t at);
    std::size_t countGlossedKanji(
        std::u16string_view run,
        const std::vector<uint8_t>& gloss,
        const std::vector<uint8_t>& after
    ) const;
    void appendKana(const std::vector<uint8_t>& kana, std::vector<int>& out) const;

    void spellWord(const std::string& word, std::vector<int>& out) const;
    void guessSpelling(std::string_view letters, std::vector<int>& out) const;
    bool findWord(std::string_view word, Bytes& out) const;

    int compareKanji(int index, std::u16string_view kanji, const uint8_t* after, int afterCount) const;
    int findKanji(std::u16string_view kanji, const uint8_t* after, int afterCount) const;
    int bestKanji(std::u16string_view kanji, const uint8_t* after, int afterCount, bool insideRun) const;
    std::vector<Reading> splitKanji(std::u16string_view kanji, const uint8_t* after, int afterCount) const;

    bool valid_ = false;
    Hanzi mandarin_;

    Hanzi cantonese_;
    const uint8_t* cantoneseWords_ = nullptr;
    const uint8_t* cantoneseReadings_ = nullptr;
    std::vector<uint32_t> cantoneseWordAt_;
    int longestCantoneseWord_ = 0;

    const char* words_ = nullptr;
    const uint8_t* wordSymbols_ = nullptr;
    std::vector<uint32_t> wordAt_;
    std::vector<uint32_t> wordSymbolsAt_;
    std::vector<Spelling> spellings_;

    std::vector<Bytes> kana_;
    Bytes vowels_;
    Bytes glide_;
    const uint8_t* kanji_ = nullptr;
    const uint8_t* after_ = nullptr;
    const uint8_t* readings_ = nullptr;
    const uint8_t* cost_ = nullptr;
    std::vector<uint32_t> kanjiAt_;
    std::vector<uint32_t> afterAt_;
    std::vector<uint32_t> readingsAt_;
    int longestKanji_ = 1;
};

} // namespace neri::lyricalign

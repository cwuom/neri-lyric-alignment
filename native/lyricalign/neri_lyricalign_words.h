#pragma once

#include "lyricalign/neri_lyricalign_ctc.h"

#include <vector>

namespace neri::lyricalign {

/**
 * With the line positions fixed, decides again at which frame every unit of a line starts
 *
 * Aligning a whole song follows only the single best path; over loud accompaniment, a slightly worse path can shift a whole run of units.
 * Here all ways of singing a line within its own stretch are added up by probability, and every unit takes the place where the probability is most concentrated. Units that were not aligned stay as they are;
 * hints are the ones used for the alignment, empty without line times
 */
void settleWords(const FrameScores& scores, const Lyrics& lyrics, const std::vector<LineHint>& hints, std::vector<Span>& spans);

} // namespace neri::lyricalign

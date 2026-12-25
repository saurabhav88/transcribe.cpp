#include "language_lock.h"

#include <cctype>
#include <cstddef>
#include <cstring>

namespace transcribe::parakeet {

namespace {

enum class Script { none, latin, cyrillic, greek };

// The 25 languages of the multilingual model.
Script script_for(const std::string & code) {
    if (code == "ru" || code == "uk" || code == "bg") {
        return Script::cyrillic;
    }
    if (code == "el") {
        return Script::greek;
    }
    static const char * const latin[] = { "en", "es", "fr", "de", "it", "pt", "ro", "nl", "da", "sv", "fi",
                                          "hu", "et", "lv", "lt", "mt", "pl", "cs", "sk", "sl", "hr" };
    for (const char * candidate : latin) {
        if (code == candidate) {
            return Script::latin;
        }
    }
    return Script::none;
}

bool in(uint32_t cp, uint32_t first, uint32_t last) {
    return cp >= first && cp <= last;
}

bool neutral_punctuation(uint32_t cp) {
    return in(cp, 0x2010, 0x2027) || cp == 0x00AB || cp == 0x00BB || cp == 0x2039 || cp == 0x203A;
}

// Unicode category Sc.
bool currency(uint32_t cp) {
    return cp == 0x0024 || in(cp, 0x00A2, 0x00A5) || cp == 0x058F || cp == 0x060B || in(cp, 0x07FE, 0x07FF) ||
           in(cp, 0x09F2, 0x09F3) || cp == 0x09FB || cp == 0x0AF1 || cp == 0x0BF9 || cp == 0x0E3F || cp == 0x17DB ||
           in(cp, 0x20A0, 0x20C0) || cp == 0xA838 || cp == 0xFDFC || cp == 0xFE69 || cp == 0xFF04 ||
           in(cp, 0xFFE0, 0xFFE1) || in(cp, 0xFFE5, 0xFFE6) || in(cp, 0x11FDD, 0x11FE0) || cp == 0x1E2FF ||
           cp == 0x1ECB0;
}

bool ascii_not_letter(uint32_t cp) {
    return in(cp, 0x20, 0x7F) && !in(cp, 'A', 'Z') && !in(cp, 'a', 'z');
}

bool allowed_in(Script script, uint32_t cp) {
    if (neutral_punctuation(cp) || currency(cp)) {
        return true;
    }
    switch (script) {
        case Script::latin:
            return in(cp, 0x20, 0x7F) || in(cp, 0x00A0, 0x024F) || in(cp, 0x0300, 0x036F) || in(cp, 0x1E00, 0x1EFF);
        case Script::cyrillic:
            return in(cp, 0x0400, 0x04FF) || ascii_not_letter(cp);
        case Script::greek:
            return in(cp, 0x0370, 0x03FF) || in(cp, 0x1F00, 0x1FFF) || in(cp, 0x0300, 0x036F) || ascii_not_letter(cp);
        case Script::none:
            return true;
    }
    return true;
}

// The next code point of a UTF-8 string; a broken byte reads as U+FFFD.
uint32_t next_code_point(const std::string & s, size_t & i) {
    const auto     lead  = static_cast<unsigned char>(s[i++]);
    const int      extra = lead < 0x80 ? 0 : (lead >> 5) == 0x6 ? 1 : (lead >> 4) == 0xE ? 2 : (lead >> 3) == 0x1E ? 3 : -1;
    if (extra <= 0) {
        return extra == 0 ? lead : 0xFFFD;
    }
    uint32_t cp = lead & (0x3Fu >> extra);
    for (int k = 0; k < extra; ++k) {
        if (i >= s.size() || (static_cast<unsigned char>(s[i]) & 0xC0) != 0x80) {
            return 0xFFFD;
        }
        cp = (cp << 6) | (static_cast<unsigned char>(s[i++]) & 0x3F);
    }
    return cp;
}

const char * const kWordMarker = "\xE2\x96\x81";  // U+2581

// Letters only: the Greek question mark and ano teleia are not among them.
bool greek_letter(uint32_t cp) {
    return in(cp, 0x0370, 0x0373) || cp == 0x0386 || in(cp, 0x0388, 0x03FF) || in(cp, 0x1F00, 0x1FFF);
}

// "<unk>" and the like.
bool control_piece(const std::string & piece) {
    const size_t first = piece.find_first_not_of(" \t\r\n");
    const size_t last  = piece.find_last_not_of(" \t\r\n");
    return first != std::string::npos && last > first && piece[first] == '<' && piece[last] == '>';
}

bool piece_allowed(const std::string & piece, Script script) {
    std::string text = piece;
    for (size_t at = text.find(kWordMarker); at != std::string::npos; at = text.find(kWordMarker)) {
        text.erase(at, 3);
    }
    for (size_t i = 0; i < text.size();) {
        if (!allowed_in(script, next_code_point(text, i))) {
            return false;
        }
    }
    return true;
}

// Common English words the model is prone to write in French speech.
bool blocked_in_french(const std::string & piece) {
    static const char * const words[] = {
        " the",   " The",   " and",   " And",   " they",  " you",  " You",   " with",  " that",  " That",  " this",
        " This",  " have",  " from",  " was",   " Was",   " were", " are",   " been",  " would", " could", " will",
        " their", " there", " when",  " what",  " where", " which", " who",  " not",   " But",   " but",   " So",
        " so",    " It",    " we",    " We",    " our",   " your", " my",    " him",   " her",   " them",  " these",
    };
    std::string text = piece;
    for (size_t at = text.find(kWordMarker); at != std::string::npos; at = text.find(kWordMarker, at + 1)) {
        text.replace(at, 3, " ");
    }
    for (const char * word : words) {
        if (text == word) {
            return true;
        }
    }
    return false;
}

uint32_t last_code_point(const std::string & s) {
    uint32_t last = 0;
    for (size_t i = 0; i < s.size();) {
        last = next_code_point(s, i);
    }
    return last;
}

// The piece starts a new word or is punctuation, so the word before it has ended.
bool starts_a_break(const std::string & piece) {
    if (piece.compare(0, 3, kWordMarker) == 0) {
        return true;
    }
    size_t         i     = 0;
    const uint32_t first = next_code_point(piece, i);
    return first == ' ' || (first < 0x80 && std::ispunct(static_cast<int>(first)) != 0) || neutral_punctuation(first) ||
           first == 0x037E || first == 0x0387;
}

}  // namespace

LanguageLock make_language_lock(const std::vector<std::string> & pieces, int blank_id, const char * language) {
    LanguageLock lock;
    if (language == nullptr) {
        return lock;
    }
    std::string code(language);
    for (char & c : code) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    const Script script = script_for(code);
    if (script == Script::none) {
        return lock;
    }
    const bool french = code == "fr";
    lock.allowed.assign(pieces.size(), 0);
    lock.special.assign(pieces.size(), 0);
    if (french) {
        lock.blocked.assign(pieces.size(), 0);
    }
    for (size_t i = 0; i < pieces.size(); ++i) {
        if (static_cast<int>(i) == blank_id) {
            continue;
        }
        if (control_piece(pieces[i])) {
            lock.special[i] = 1;
            continue;
        }
        lock.allowed[i] = piece_allowed(pieces[i], script) ? 1 : 0;
        if (french) {
            lock.blocked[i] = blocked_in_french(pieces[i]) ? 1 : 0;
        }
    }
    return lock;
}

int locked_choice(const float * scores, int n_scores, int blank_id, int choice, const LanguageLock & lock) {
    if (choice == blank_id || lock.empty() ||
        (choice < static_cast<int>(lock.special.size()) && lock.special[choice] != 0)) {
        return choice;
    }
    const auto allowed = [&](int i) {
        return lock.allowed.empty() || (i < static_cast<int>(lock.allowed.size()) && lock.allowed[i] != 0);
    };
    const auto blocked = [&](int i) {
        return i < static_cast<int>(lock.blocked.size()) && lock.blocked[i] != 0;
    };
    const auto best = [&](bool skip_blocked) {
        int found = -1;
        for (int i = 0; i < n_scores; ++i) {
            if (i == blank_id || !allowed(i) || (skip_blocked && blocked(i))) {
                continue;
            }
            if (found < 0 || scores[i] > scores[found]) {
                found = i;
            }
        }
        return found;
    };
    // The same two steps as the app's own decoder: script first, then the block list.
    if (!allowed(choice)) {
        const int inside = best(/*skip_blocked=*/false);
        if (inside >= 0) {
            choice = inside;
        }
    }
    if (blocked(choice)) {
        const int other = best(/*skip_blocked=*/true);
        if (other >= 0) {
            choice = other;
        }
    }
    return choice;
}

std::vector<uint8_t> mark_greek_final_sigma(const std::vector<const std::string *> & pieces,
                                            const std::vector<uint8_t> &             special) {
    std::vector<uint8_t> marks(pieces.size(), 0);
    for (size_t i = 1; i < pieces.size(); ++i) {
        if (*pieces[i] != "<unk>" || !greek_letter(last_code_point(*pieces[i - 1]))) {
            continue;
        }
        size_t next = i + 1;
        while (next < pieces.size() && (special[next] != 0 || pieces[next]->empty())) {
            ++next;
        }
        marks[i] = next == pieces.size() || starts_a_break(*pieces[next]) ? 1 : 0;
    }
    return marks;
}

}  // namespace transcribe::parakeet

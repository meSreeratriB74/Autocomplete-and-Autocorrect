"""
Autocorrect Module
Uses Levenshtein Distance + Frequency Ranking
"""

from collections import Counter
import textdistance


def build_vocab(tokens_list):
    """
    Build vocabulary and word frequency dictionary.
    """

    all_words = []

    for tokens in tokens_list:
        all_words.extend(tokens)

    word_freq = Counter(all_words)
    vocab = set(word_freq.keys())

    return vocab, word_freq


def fast_autocorrect(word, vocab, word_freq, top_n=5):
    """
    Returns Top-N autocorrect suggestions.

    Parameters
    ----------
    word : str
        Misspelled word

    vocab : set
        Vocabulary

    word_freq : Counter
        Word frequency dictionary

    top_n : int
        Number of suggestions

    Returns
    -------
    list
        List of suggested words
    """

    word = word.lower().strip()

    if word == "":
        return []

    # Already correct
    if word in vocab:
        return [word]

    candidates = []

    max_freq = max(word_freq.values())

    for vocab_word in vocab:

        # Length filter
        if abs(len(vocab_word) - len(word)) > 2:
            continue

        similarity = textdistance.levenshtein.normalized_similarity(
            word,
            vocab_word
        )

        # Ignore poor matches
        if similarity < 0.60:
            continue

        freq_score = word_freq[vocab_word] / max_freq

        final_score = (
            similarity * 0.85 +
            freq_score * 0.15
        )

        candidates.append(
            (
                vocab_word,
                final_score
            )
        )

    candidates.sort(
        key=lambda x: x[1],
        reverse=True
    )

    suggestions = [word for word, score in candidates[:top_n]]

    return suggestions


def correct_word(word, vocab, word_freq):
    """
    Returns the single best correction.
    """

    suggestions = fast_autocorrect(
        word,
        vocab,
        word_freq,
        top_n=1
    )

    if suggestions:
        return suggestions[0]

    return word


def test_autocorrect(vocab, word_freq):
    """
    Test function
    """

    test_words = [
        "goverment",
        "machne",
        "teh",
        "reporrt",
        "enviroment",
        "busines",
        "governor",
        "educaton"
    ]

    print("=" * 50)

    for word in test_words:

        suggestions = fast_autocorrect(
            word,
            vocab,
            word_freq
        )

        print(f"{word}  --->  {suggestions}")

    print("=" * 50)
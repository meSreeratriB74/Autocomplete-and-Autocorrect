def evaluate_autocomplete(test_words, autocomplete_fn, bigram_freq):
    correct = 0
    total = len(test_words)

    for w in test_words:
        suggestions = autocomplete_fn(w, bigram_freq)

        if len(suggestions) > 0:
            correct += 1

    return correct / total


def evaluate_autocorrect(test_cases, autocorrect_fn, vocab, word_freq):
    correct = 0
    total = len(test_cases)

    for wrong, right in test_cases.items():
        prediction = autocorrect_fn(wrong, vocab, word_freq)

        if prediction == right:
            correct += 1

    return correct / total
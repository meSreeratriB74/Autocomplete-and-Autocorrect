from collections import defaultdict, Counter

def build_bigram(tokens_list):
    """
    Build bigram frequency model
    """
    bigram_freq = defaultdict(Counter)

    for tokens in tokens_list:
        for i in range(len(tokens) - 1):
            bigram_freq[tokens[i]][tokens[i + 1]] += 1

    return bigram_freq


def autocomplete(word, bigram_freq, top_k=3):
    """
    Predict next words using bigram model
    """
    word = word.lower()
    return bigram_freq.get(word, Counter()).most_common(top_k)
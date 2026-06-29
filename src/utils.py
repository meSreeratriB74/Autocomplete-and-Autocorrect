import matplotlib.pyplot as plt
from collections import Counter

def plot_bar(labels, values, title):
    plt.bar(labels, values)
    plt.title(title)
    plt.show()


def plot_word_frequency(tokens_list, top_n=10):
    all_words = []
    for tokens in tokens_list:
        all_words.extend(tokens)

    freq = Counter(all_words)
    common = freq.most_common(top_n)

    words = [w for w, c in common]
    counts = [c for w, c in common]

    plt.bar(words, counts)
    plt.xticks(rotation=45)
    plt.title("Top Words Frequency")
    plt.show()
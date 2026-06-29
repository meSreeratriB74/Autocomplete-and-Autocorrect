import re

def clean_text(text):
    """
    Clean raw text:
    - lowercase
    - remove special characters
    - tokenize
    """
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", "", text)
    tokens = text.split()
    return tokens


def preprocess_dataframe(df, text_column="text"):
    """
    Apply preprocessing to dataframe
    """
    df = df.copy()
    df["clean_text"] = df[text_column].apply(lambda x: str(x).lower())
    df["tokens"] = df["clean_text"].apply(clean_text)
    return df
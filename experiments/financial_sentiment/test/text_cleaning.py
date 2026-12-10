"""
Text-cleaning step shared between prepare_tokenizer.py (fits the tokenizer
once) and test/task.py's preprocessing() (encodes with it). Factored out into
its own module so the exact same cleaning logic (regex, lowercasing, stopword
removal, stemming) is guaranteed to run identically in both places - the
tokenizer must see text cleaned exactly the way it will be encoded later.

This is unchanged from the original preprocessing() logic in task.py; only
the one_hot() encoding step downstream of this was replaced (T2).
"""
import re

from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

_ps = PorterStemmer()
_stopwords_en = set(stopwords.words("english"))


def clean_corpus(texts):
    corpus = []
    for text in texts:
        review = re.sub("[^a-zA-Z]", " ", text)
        review = review.lower().split()
        review = [_ps.stem(word) for word in review if word not in _stopwords_en]
        corpus.append(" ".join(review))
    return corpus

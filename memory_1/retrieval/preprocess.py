"""Text preprocessing for retriever."""

import re

import nltk
from bs4 import BeautifulSoup
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Bootstrap NLTK data on first import
def _ensure_nltk():
    for resource in ("wordnet", "stopwords", "punkt"):
        try:
            nltk.data.find(resource)
        except LookupError:
            nltk.download(resource, quiet=True)


_ensure_nltk()

_stop = stopwords.words("english")
_lemmatizer = WordNetLemmatizer()

EMOJI_PATTERN = re.compile(
    "["
    "\U0001F600-\U0001F64F"
    "\U0001F300-\U0001F5FF"
    "\U0001F680-\U0001F6FF"
    "\U0001F1E0-\U0001F1FF"
    "\U00002702-\U000027B0"
    "\U000024C2-\U0001F251"
    "]+",
    flags=re.UNICODE,
)
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")


def text_cleaning(text: str) -> str:
    """Clean text for retriever: remove URLs, HTML, emojis, special chars, lemmatize, remove stopwords."""
    if not text:
        return ""

    text = URL_PATTERN.sub("", text)
    soup = BeautifulSoup(text, "lxml")
    text = soup.get_text()
    text = EMOJI_PATTERN.sub("", text)
    text = re.sub(r"[^a-zA-Z\d]", " ", text)
    text = re.sub(r" +", " ", text)
    text = text.strip().lower()
    text = " ".join(_lemmatizer.lemmatize(word) for word in text.split())
    text = " ".join(word for word in text.split() if word not in _stop)
    return text

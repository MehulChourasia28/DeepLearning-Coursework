"""Tweet normalisation, tokenisation and a training-only vocabulary."""
import html
import re
from collections import Counter

# special tokens: padding (id 0), unknown word (id 1), and placeholders for links and @mentions
PAD, UNK, URL, USER = "<pad>", "<unk>", "<url>", "<user>"

# patterns used by normalise() and tokenize()
_MOJIBAKE_HINT = re.compile("[âÃÂð]")  # characters that only appear in badly decoded UTF-8
_URL = re.compile(r"(?:https?://|www\.)\S*", re.IGNORECASE)
_USER = re.compile(r"@\w+")
_RETWEET = re.compile(r"^\s*RT\b:?", re.IGNORECASE)
_QUOTES = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"'})
# placeholders, words (incl. apostrophes) and ! / ?
_TOKEN = re.compile(r"<url>|<user>|[^\W_]+(?:'[^\W_]+)?|[!?]")


def fix_mojibake(text):
    """Fix UTF-8 that was decoded as cp1252 ('Weâ€™re' -> 'We’re'). Leaves the text alone if that fails."""
    if not _MOJIBAKE_HINT.search(text):
        return text
    try:
        return text.encode("cp1252").decode("utf-8")
    except UnicodeError:
        return text


def normalise(text):
    """Clean a tweet: fix encoding, drop RT, replace URLs and mentions, lowercase."""
    text = html.unescape(fix_mojibake(text)).translate(_QUOTES)
    text = _RETWEET.sub(" ", text)
    text = _URL.sub(f" {URL} ", text)
    text = _USER.sub(f" {USER} ", text)
    return text.replace("#", " ").lower()


def tokenize(text):
    """Normalise a tweet and split it into tokens."""
    return _TOKEN.findall(normalise(text))


class Vocab:
    """Token <-> id. 0 is padding, 1 is unknown."""

    def __init__(self, itos):
        """Index tokens in the given order; padding and unknown come first."""
        self.itos = list(itos)
        self.stoi = {token: index for index, token in enumerate(self.itos)}
        assert self.itos[:2] == [PAD, UNK]

    @classmethod
    def build(cls, token_lists, min_freq=2, max_size=None):
        """Build a vocabulary from training tokens seen at least min_freq times."""
        counts = Counter(token for tokens in token_lists for token in tokens)
        kept = sorted((t for t, c in counts.items() if c >= min_freq and t not in (PAD, UNK)),
                      key=lambda t: (-counts[t], t))
        return cls([PAD, UNK] + kept[:max_size])

    def __len__(self):
        """Vocabulary size, including padding and unknown."""
        return len(self.itos)

    def encode(self, tokens, max_len):
        """Padded/truncated ids and the real length. An empty tweet becomes a single <unk>."""
        ids = [self.stoi.get(token, 1) for token in tokens[:max_len]] or [1]
        return ids + [0] * (max_len - len(ids)), len(ids)

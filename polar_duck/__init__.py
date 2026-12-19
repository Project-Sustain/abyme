import unicodedata

SPECIAL_TOKENS = ("[START]", "[END]", "[ENT]")  # BLINK mention markers + title/text separator (RoBERTa has no [unused] slots)


def norm_mention(s):
    """Key for the p(e|m) prior table; port of ReFinED normalize_surface_form(remove_the=True), so keys hit pem.lmdb."""
    s = s.lower()
    s = s[4:] if s[:4] == "the " else s
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()  # shortcut: NFKD ascii-fold instead of unidecode; non-Latin-script mentions miss their prior; install unidecode to match exactly
    return s.replace(".", "").strip(" ").replace('"', "").replace("'s", "").replace("'", "").replace("`", "")

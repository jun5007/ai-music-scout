from scripts.step21_lyrics_audit import prompt_features


def test_section_marker_with_body_is_only_a_candidate() -> None:
    feature = prompt_features("[Verse 1]\nOne line of an original test text\nA second sufficiently long original test line\n[Chorus]\nRepeated test words here")
    assert feature["category"] == "marker_with_body"
    assert feature["marker_names"] == ["verse", "chorus"]


def test_marker_without_body_is_not_called_lyrics() -> None:
    feature = prompt_features("[Instrumental]")
    assert feature["category"] == "marker_without_sufficient_body"
    assert feature["explicit_instrumental"] is True


def test_explicit_instrumental_without_body_is_separate() -> None:
    feature = prompt_features("Instrumental only, no vocals, slow piano")
    assert feature["category"] == "explicit_instrumental_without_lyric_body"


def test_unmarked_multiline_text_remains_an_unverified_candidate() -> None:
    feature = prompt_features("\n".join([
        "This is a sufficiently long first original test line",
        "This is another original line for structural testing",
        "A third line keeps the candidate multiline structure",
        "The final line makes the text long enough for the rule",
    ]))
    assert feature["category"] == "unmarked_multiline_candidate"
    assert feature["marker_count"] == 0


def test_short_or_tag_like_prompt_is_not_called_lyrics() -> None:
    feature = prompt_features("piano, ambient, instrumental")
    assert feature["category"] == "explicit_instrumental_without_lyric_body"

from docqa.text import fold, split_sentences, tokenize, turkish_lower


def test_turkish_lower_handles_dotted_and_dotless_i() -> None:
    assert turkish_lower("İSTANBUL") == "istanbul"
    assert turkish_lower("IŞIK") == "ışık"


def test_fold_maps_turkish_letters_to_ascii() -> None:
    assert fold("Çağrı Ödeme Şubesi Üsküdar") == "cagri odeme subesi uskudar"


def test_tokenize_stems_inflections_to_the_same_term() -> None:
    assert tokenize("sözleşmenin")[0] == tokenize("sözleşmeler")[0] == tokenize("sozlesmede")[0]


def test_tokenize_drops_stopwords_and_keeps_numbers() -> None:
    assert tokenize("Bu belge ve 2024 yılı için geçerli mi?") == ["belge", "2024", "yili", "gecer"]


def test_split_sentences_keeps_abbreviations_together() -> None:
    text = "Ofis malzemeleri (kalem, kâğıt vb.) Satın alma ekibinden istenir. İzinler İK'ya bildirilir!"
    assert split_sentences(text) == [
        "Ofis malzemeleri (kalem, kâğıt vb.) Satın alma ekibinden istenir.",
        "İzinler İK'ya bildirilir!",
    ]


def test_split_sentences_does_not_split_decimals() -> None:
    assert split_sentences("Saat 09.30 ile 18.00 arası çalışılır. Sonra eve gidilir.") == [
        "Saat 09.30 ile 18.00 arası çalışılır.",
        "Sonra eve gidilir.",
    ]

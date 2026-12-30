from dl_roadmap.data import Lang, make_synthetic_regression_dataset


def test_synthetic_regression_split_and_shapes() -> None:
    x_train, x_val, y_train, y_val, coef, bias = make_synthetic_regression_dataset(
        n_samples=50, n_features=3, noise=0.0, test_size=0.2
    )

    assert tuple(x_train.shape) == (40, 3)
    assert tuple(x_val.shape) == (10, 3)
    assert tuple(y_train.shape) == (40, 1)
    assert tuple(y_val.shape) == (10, 1)
    assert tuple(coef.shape) == (3,)
    assert isinstance(bias, float)


def test_lang_grows_without_duplicates() -> None:
    lang = Lang("test")

    lang.add_sentence("hello world hello")

    assert len(lang) == 6
    assert lang.get_by_word("hello") == 4
    assert lang.get_by_token(5) == "world"

from triage import figures


def test_every_figure_is_drawn(monkeypatch, tmp_path):
    monkeypatch.setattr(figures, "FIGURES_DIR", tmp_path)
    figures.draw_all()
    assert {path.stem for path in tmp_path.iterdir()} == figures.FIGURES.keys()

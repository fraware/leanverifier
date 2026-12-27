"""Keep the offline demo's exact numeric inputs in sync with the replay."""

import json
from pathlib import Path

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


def test_browser_examples() -> None:
    html = (EXAMPLES / "LeanVerifier.html").read_text(encoding="utf-8")
    demo, *models = json.loads(html.split("const models = ", 1)[1].split(";", 1)[0])
    assert demo["weights"] == ["1", "1", "-2"]
    assert demo["bias"] == "0"
    assert demo["samples"] == [{"input": [x, "0", "0"]} for x in ("2", "-2")]
    assert len(models) == 10
    for index, browser in enumerate(models):
        fold, i = divmod(index, 2)
        suffix = f"-fold{fold}" if fold else ""
        prefix = EXAMPLES / "iris" / f"{i}-{i + 1}{suffix}"
        model = json.loads(Path(f"{prefix}-model.json").read_bytes())
        heldout = json.loads(Path(f"{prefix}-heldout.json").read_bytes())
        assert browser["weights"] == model["weights"]
        assert browser["bias"] == model["bias"]
        assert browser["samples"] == [
            {key: record[key] for key in ("row", "input", "label")} for record in heldout
        ]

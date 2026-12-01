import json
import subprocess
import sys
from pathlib import Path

import pytest

from evaluation.behavior_stats import behavior

ROOT = Path(__file__).resolve().parents[1]
DIST = {"Start": 2, "Middle": 1, "Goal": 0, "Dead_end": None}


def follow(title):
    """A follow_link tool call."""
    return {"name": "follow_link", "arguments": {"title": title}}


BACK = {"name": "go_back", "arguments": {}}


def episode(path, calls, success):
    """A minimal evaluation episode toward Goal."""
    return {"start": path[0], "target": "Goal", "path": path, "tool_calls": calls, "success": success}


def test_counts_back_new_pages_progress_and_closest_approach():
    """Three routes to Goal (distances: Start 2, Middle 1, Goal 0, Dead_end unreachable).

    Route 1 succeeds via Start, Middle, back to Start, Middle, Goal: 4 actions, 2 new
    pages, 3 progress steps. Route 2 fails via Dead_end and back: 1 new page, no
    progress (leaving the dead end does not count). Route 3 fails via Middle and back:
    1 new page, 1 progress step, halfway to the target.
    """
    episodes = [
        episode(["Start", "Middle", "Start", "Middle", "Goal"],
                [follow("Middle"), BACK, follow("Middle"), follow("Goal")], True),
        episode(["Start", "Dead_end", "Start"], [follow("Dead end"), BACK], False),
        episode(["Start", "Middle", "Start"], [follow("Middle"), BACK], False),
    ]
    stats = behavior(episodes, lambda page, target: DIST[page])
    assert stats["actions"] == 8
    assert stats["go_back"] == pytest.approx(3 / 8)
    assert stats["new_pages_per_action"] == pytest.approx(4 / 8)
    assert stats["progress_steps"] == pytest.approx(4 / 8)
    assert stats["closest_approach_failures"] == pytest.approx((0 + 0.5) / 2)
    assert stats["failed_episodes"] == 2


def test_mismatched_actions_and_path_are_rejected():
    """A route whose actions and path lengths disagree is an error."""
    with pytest.raises(ValueError):
        behavior([episode(["Start", "Middle"], [], False)], lambda page, target: DIST[page])


def test_command_line_on_fixture_files(tmp_path):
    """The command reads a result file and the distance matrix and prints every measure."""
    articles = {
        "Start": {"title": "Start", "text": "Start.", "outgoing": ["Middle", "Dead_end"]},
        "Middle": {"title": "Middle", "text": "Middle.", "outgoing": ["Goal"]},
        "Goal": {"title": "Goal", "text": "Goal.", "outgoing": ["Start"]},
        "Dead_end": {"title": "Dead end", "text": "Dead end.", "outgoing": []},
    }
    (tmp_path / "data/processed").mkdir(parents=True)
    (tmp_path / "data/raw/graph").mkdir(parents=True)
    (tmp_path / "data/processed/articles.json").write_text(json.dumps(articles), encoding="utf-8")
    (tmp_path / "data/processed/article_order.json").write_text(json.dumps(list(articles)), encoding="utf-8")
    (tmp_path / "data/raw/graph/shortest-path-distance-matrix.txt").write_text(
        "0121\n2013\n1202\n___0\n", encoding="utf-8")
    results = tmp_path / "results.json"
    results.write_text(json.dumps({
        "episodes": [episode(["Start", "Middle", "Goal"], [follow("Middle"), follow("Goal")], True)],
        "route_audit": {"target_clicked_count": 1, "direct_target_opportunities": 1},
    }), encoding="utf-8")
    out = subprocess.run([sys.executable, "-m", "evaluation.behavior_stats", str(results),
                          "--articles", str(tmp_path / "data/processed/articles.json")],
                         cwd=tmp_path, env={"PYTHONPATH": str(ROOT)}, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "progress_steps: 1.000" in out.stdout and "visible_target_taken: 1/1" in out.stdout

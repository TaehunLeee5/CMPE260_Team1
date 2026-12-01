import json
import sys

import pytest

from evaluation import example_game
from evaluation.example_game import pick_episode, replay, shorten, to_ascii, to_latex
from environment.environment import WikiGameEnv
from llm_policy_test import policy
from policy.llm_policy import WikiGamePolicy

FILLERS = [f"Alpha {i:02d}" for i in range(30)]


def follow(title):
    """A recorded follow_link tool call."""
    return {"name": "follow_link", "arguments": {"title": title}}


def game_files(root):
    """A graph where the start page lists 31 links and the chosen one sorts last."""
    articles = {
        "Start": {"title": "Start", "text": " ".join(f"word{i}" for i in range(100)),
                  "outgoing": [name.replace(" ", "_") for name in FILLERS] + ["Zeta"]},
        "Zeta": {"title": "Zeta", "text": "Zeta page.", "outgoing": ["Goal", "Start"]},
        "Goal": {"title": "Goal", "text": "Goal page.", "outgoing": ["Start"]},
    }
    for name in FILLERS:
        articles[name.replace(" ", "_")] = {"title": name, "text": "Filler.", "outgoing": ["Start"]}
    episode = {"start": "Start", "target": "Goal", "path": ["Start", "Zeta", "Goal"],
               "tool_calls": [follow("Zeta"), follow("Goal")], "success": True, "clicks": 2,
               "shortest_distance": 2}
    longer = dict(episode, path=["Start", "Alpha_00", "Start"], clicks=3, success=True,
                  tool_calls=[follow("Alpha 00")])
    results = {"settings": {"model": "tiny", "max_input_tokens": 4096, "prompt_style": "article_text",
                            "no_revisits": True, "max_clicks": 20, "self_links": False},
               "episodes": [longer, episode]}
    (root / "articles.json").write_text(json.dumps(articles), encoding="utf-8")
    (root / "results.json").write_text(json.dumps(results), encoding="utf-8")
    return articles, results


def game_policy(policy):
    """The tiny test tokenizer behind a policy with the no-revisit rule."""
    game = WikiGamePolicy(model=policy.model, tokenizer=policy.tokenizer)
    game.no_revisits = True
    return game


def test_picks_a_distance_two_game_solved_along_a_shortest_path(tmp_path):
    """By default, a distance-2 game solved in 2 actions; one-click and detour games are skipped."""
    articles, results = game_files(tmp_path)
    one_click = {"start": "Zeta", "target": "Goal", "path": ["Zeta", "Goal"], "tool_calls": [follow("Goal")],
                 "success": True, "clicks": 1, "shortest_distance": 1}
    detour = dict(results["episodes"][1], start="Alpha_00", path=["Alpha_00", "Start", "Zeta", "Goal"], clicks=3)
    results["episodes"] = [one_click, detour] + results["episodes"]
    assert pick_episode(results, articles)["path"] == ["Start", "Zeta", "Goal"]
    assert pick_episode(results, articles, distance=1)["path"] == ["Zeta", "Goal"]
    with pytest.raises(ValueError, match="distance 3"):
        pick_episode(results, articles, distance=3)
    with pytest.raises(ValueError, match="distance 2"):
        pick_episode({"episodes": [one_click, detour]}, articles)
    with pytest.raises(ValueError, match="No episode"):
        pick_episode(results, articles, "Goal", "Start")


def test_replay_gives_exact_prompts_and_shortened_display(policy, tmp_path):
    """Each step's prompt is rebuilt, the route is checked, and the display keeps the chosen link."""
    articles, results = game_files(tmp_path)
    env = WikiGameEnv(articles_path=tmp_path / "articles.json", max_clicks=20, self_links=False)
    steps = replay(env, game_policy(policy), results["episodes"][1])
    assert [output for _, output, _ in steps] == [
        '<tool_call>\n{"name": "follow_link", "arguments": {"title": "Zeta"}}\n</tool_call>',
        '<tool_call>\n{"name": "follow_link", "arguments": {"title": "Goal"}}\n</tool_call>']
    first = shorten(steps[0][0], "Zeta", text_words=10, max_links=5)
    assert first.startswith("SYSTEM:\n") and "USER:\n" in first and "ASSISTANT:" in first
    assert "<|im_start|>" not in first and "<|im_end|>" not in first
    assert "cannot be followed again" in first
    assert "- Alpha 04\n[... 25 more links ...]\n- Zeta\n" in first
    assert "word9 [... rest of the article text ...]" in first and "word10" not in first
    second = shorten(steps[1][0], "Goal", text_words=10, max_links=5)
    assert "- Start (visited)" in second and "Back: Start" in second

    latex = to_latex(results["episodes"][1], articles, steps, 10, 5, "final GRPO agent")
    assert latex.count("\\begin{lstlisting}") == 4 and latex.isascii()
    step2 = latex.split("Step 2: LLM input")[1].split("\\end{lstlisting}")[0]
    assert "[SYSTEM message and tools as in Step 1]" in step2 and "SYSTEM:\n" not in step2
    assert "\n\nUSER:\n" in first and "\n\nASSISTANT:\n" in first
    assert "Start $\\rightarrow$ Zeta $\\rightarrow$ Goal" in latex


def test_replay_rejects_calls_that_do_not_match(policy, tmp_path):
    """A call that is not legal at that step, or a route that does not match, stops the replay."""
    articles, results = game_files(tmp_path)
    env = WikiGameEnv(articles_path=tmp_path / "articles.json", max_clicks=20, self_links=False)
    wrong = dict(results["episodes"][1], tool_calls=[follow("Goal")])
    with pytest.raises(ValueError, match="not available"):
        replay(env, game_policy(policy), wrong)
    mismatched = dict(results["episodes"][1], path=["Start", "Alpha_00"], tool_calls=[follow("Zeta")])
    with pytest.raises(ValueError, match="differs from the recorded route"):
        replay(env, game_policy(policy), mismatched)


def test_ascii_for_latex():
    """Accents, curly quotes and dashes become plain ASCII."""
    assert to_ascii("Côte d’Ivoire – “Zürich”…") == "Cote d'Ivoire - \"Zurich\"..."
    assert to_ascii("北京") == "??"


def test_command_writes_the_latex_file(policy, tmp_path, monkeypatch, capsys):
    """The real command, with the tiny tokenizer standing in for Qwen's."""
    import transformers
    game_files(tmp_path)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda name: policy.tokenizer)
    output = tmp_path / "example.tex"
    monkeypatch.setattr(sys, "argv", ["example_game", "--results", str(tmp_path / "results.json"),
                                      "--articles", str(tmp_path / "articles.json"), "--output", str(output)])
    example_game.main()
    text = output.read_text(encoding="utf-8")
    assert "\\subsection*{Example Game}" in text and "Step 2: LLM output" in text
    assert "Start -> Goal, 2 actions" in capsys.readouterr().out

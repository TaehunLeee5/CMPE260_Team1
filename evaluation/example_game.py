import argparse
import json
import unicodedata
from pathlib import Path
from types import SimpleNamespace

from environment.environment import WikiGameEnv
from policy.llm_policy import WikiGamePolicy

ROOT = Path(__file__).resolve().parents[1]
ROLES = {"<|im_start|>system\n": "SYSTEM:\n", "<|im_start|>user\n": "USER:\n",
         "<|im_start|>assistant\n": "ASSISTANT:\n"}
TEXT_MARKER = "Current article text:\n"
LINKS_MARKER = "Available links:\n"
ASCII = {"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-",
         "…": "...", " ": " ", "×": "x"}


def pick_episode(results, articles, start=None, target=None, distance=2):
    """The requested episode, or a game at this shortest distance solved along a shortest path.

    Among those, the one whose pages list the fewest links is chosen, so the example stays short.
    """
    episodes = results["episodes"]
    if start or target:
        chosen = [e for e in episodes if e["start"] == start and e["target"] == target]
        if not chosen:
            raise ValueError(f"No episode from {start} to {target} in the results file.")
        return chosen[0]
    solved = [e for e in episodes
              if e["success"] and e["shortest_distance"] == distance and e["clicks"] == distance]
    if not solved:
        raise ValueError(f"No game at distance {distance} was solved along a shortest path.")
    return min(solved, key=lambda e: (sum(len(articles[page]["outgoing"]) for page in e["path"][:-1]),
                                      e["start"], e["target"]))


def replay(env, policy, episode):
    """Exact (prompt, tool call) text for every step of a recorded episode.

    Replays the recorded tool calls in the environment and checks that the route
    matches the recorded path.
    """
    env.reset(options={"start": episode["start"], "target": episode["target"]})
    steps = []
    for recorded in episode["tool_calls"]:
        observation = env.get_llm_observation()
        prompt = policy.tokenizer.decode(policy._prepare_inputs(observation, output_tokens=64)["input_ids"][0])
        calls = policy._tool_calls(observation)
        action = next((ident for ident, call in calls.items() if call == recorded), None)
        if action is None:
            raise ValueError(f"The recorded call {recorded} is not available at step {len(steps) + 1}.")
        output = "<tool_call>\n" + json.dumps(recorded, ensure_ascii=False) + "\n</tool_call>"
        steps.append((prompt, output, recorded))
        env.step(action)
    if env.history != episode["path"]:
        raise ValueError(f"Replayed route {env.history} differs from the recorded route {episode['path']}.")
    return steps


def to_ascii(text):
    """Plain ASCII for pdfLaTeX listings: accents dropped, typographic marks simplified."""
    text = "".join(ASCII.get(char, char) for char in text)
    text = "".join(char for char in unicodedata.normalize("NFKD", text) if not unicodedata.combining(char))
    return "".join(char if ord(char) < 128 else "?" for char in text)


def shorten(prompt, chosen_title, text_words, max_links):
    """Readable prompt: role labels for control tokens, short article text, long link lists cut.

    The link the model chose always stays visible.
    """
    head, rest = prompt.split(LINKS_MARKER, 1)
    links, rest = rest.split("\n\n" + TEXT_MARKER, 1)
    text, tail = rest.split("<|im_end|>", 1)
    lines = links.split("\n")
    if len(lines) > max_links:
        keep = set(range(max_links))
        keep.update(i for i, line in enumerate(lines) if chosen_title and line == f"- {chosen_title}")
        shown, skipped = [], 0
        for i, line in enumerate(lines):
            if i in keep:
                if skipped:
                    shown.append(f"[... {skipped} more links ...]")
                    skipped = 0
                shown.append(line)
            else:
                skipped += 1
        if skipped:
            shown.append(f"[... {skipped} more links ...]")
        lines = shown
    words = text.split()
    if len(words) > text_words:
        text = " ".join(words[:text_words]) + " [... rest of the article text ...]"
    prompt = head + LINKS_MARKER + "\n".join(lines) + "\n\n" + TEXT_MARKER + text + "<|im_end|>" + tail
    for token, label in ROLES.items():
        prompt = prompt.replace(token, label)
    prompt = prompt.replace("<|im_end|>\n", "\n").replace("<|im_end|>", "").rstrip() + "\n"
    return prompt.replace("\nUSER:\n", "\n\nUSER:\n").replace("\nASSISTANT:\n", "\n\nASSISTANT:\n")


def to_latex(episode, articles, steps, text_words, max_links, agent):
    """The Supplementary Material example as LaTeX, ready to \\input."""
    title = lambda page: to_ascii(articles[page]["title"])
    route = " $\\rightarrow$ ".join(title(page) for page in episode["path"])
    parts = [
        "\\subsection*{Example Game}",
        f"The following example is the test task from \\textit{{{title(episode['start'])}}} to "
        f"\\textit{{{title(episode['target'])}}}, whose shortest path is {episode['shortest_distance']} links long. "
        f"The {agent} solved it in {episode['clicks']} actions: {route}. "
        "Below are the exact input the model received at each step and the tool call it produced. "
        "Role labels replace the chat template's control tokens. The system message and tool definitions are "
        "the same at every step, so later steps show only the new user message. "
        f"Article text is cut to its first {text_words} words, and link lists longer than {max_links} titles "
        "are shortened. The full prompt keeps every link and fills the rest of the 4,096-token budget "
        "with article text.",
        "",
    ]
    for number, (prompt, output, recorded) in enumerate(steps, 1):
        chosen = recorded["arguments"].get("title")
        shown = to_ascii(shorten(prompt, chosen, text_words, max_links))
        if number > 1:
            shown = "[SYSTEM message and tools as in Step 1]\n\n" + shown[shown.index("USER:\n"):]
        parts += [f"\\noindent\\textbf{{Step {number}: LLM input}}",
                  "\\begin{lstlisting}", shown.rstrip("\n"), "\\end{lstlisting}",
                  f"\\noindent\\textbf{{Step {number}: LLM output}}",
                  "\\begin{lstlisting}", to_ascii(output), "\\end{lstlisting}", ""]
    parts.append("Constrained decoding means the model only chooses among the listed links and, when it is "
                 "available, going back. Its output is the tool call itself, which the environment then executes.")
    return "\n".join(parts) + "\n"


def main():
    """Write the Supplementary Material example game for the report."""
    parser = argparse.ArgumentParser(description="Write the report's example game (LLM input and output) as LaTeX.")
    parser.add_argument("--results", type=Path,
                        default=ROOT / "evaluation/results/test500_grpo_norevisit_b40.json")
    parser.add_argument("--articles", type=Path, default=ROOT / "data/processed/articles.json")
    parser.add_argument("--start", help="Start article ID; default: chosen by --distance.")
    parser.add_argument("--target", help="Target article ID.")
    parser.add_argument("--distance", type=int, default=2,
                        help="Shortest distance of the automatically chosen game (solved in that many actions).")
    parser.add_argument("--text-words", type=int, default=60)
    parser.add_argument("--max-links", type=int, default=25)
    parser.add_argument("--agent", default="final GRPO agent")
    parser.add_argument("--output", type=Path, default=ROOT / "evaluation/results/supplementary_example.tex")
    args = parser.parse_args()

    from transformers import AutoTokenizer
    results = json.loads(args.results.read_text(encoding="utf-8"))
    settings = results["settings"]
    tokenizer = AutoTokenizer.from_pretrained(settings["model"])
    stand_in = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=40960), device="cpu", eval=lambda: None)
    policy = WikiGamePolicy(model=stand_in, tokenizer=tokenizer, max_input_tokens=settings["max_input_tokens"],
                            prompt_style=settings.get("prompt_style", "article_text"))
    policy.no_revisits = settings.get("no_revisits", False)
    env = WikiGameEnv(articles_path=args.articles, max_clicks=settings["max_clicks"],
                      self_links=settings.get("self_links", False))
    episode = pick_episode(results, env.articles, args.start, args.target, args.distance)
    steps = replay(env, policy, episode)
    args.output.write_text(to_latex(episode, env.articles, steps, args.text_words, args.max_links, args.agent),
                           encoding="utf-8")
    print(f"Episode: {episode['start']} -> {episode['target']}, {episode['clicks']} actions: "
          f"{' -> '.join(episode['path'])}")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()

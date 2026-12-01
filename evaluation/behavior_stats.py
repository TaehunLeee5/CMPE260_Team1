import argparse
import json
import math
from pathlib import Path

from environment.environment import WikiGameEnv

ROOT = Path(__file__).resolve().parents[1]


def behavior(episodes, distance):
    """Table 5 behavior measures over a list of evaluation episodes.

    distance(page, target) gives clicks, or None if unreachable; unreachable pages
    count as infinitely far. Returns:
      go_back                    share of all actions that were go_back
      new_pages_per_action       pages not seen before on the route (start counts as seen) / actions
      progress_steps             share of all actions that moved closer to the target; leaving a
                                 page that cannot reach the target does not count
      closest_approach_failures  failed episodes: (start distance - closest distance) / start
                                 distance, averaged
    """
    def d(page, target):
        value = distance(page, target)
        return math.inf if value is None else value

    actions = back = new_pages = progress = 0
    approaches = []
    for episode in episodes:
        path, target = episode["path"], episode["target"]
        calls = episode["tool_calls"]
        if len(calls) != len(path) - 1:
            raise ValueError(f"Episode {episode['start']} -> {target}: {len(calls)} actions, path {len(path)}.")
        seen = {path[0]}
        for call, here, there in zip(calls, path, path[1:]):
            actions += 1
            back += call["name"] == "go_back"
            new_pages += there not in seen
            seen.add(there)
            progress += d(here, target) < math.inf and d(there, target) < d(here, target)
        if not episode["success"]:
            start = d(path[0], target)
            closest = min(d(page, target) for page in path)
            approaches.append((start - closest) / start)
    return {
        "episodes": len(episodes), "actions": actions,
        "go_back": back / actions, "new_pages_per_action": new_pages / actions,
        "progress_steps": progress / actions,
        "closest_approach_failures": sum(approaches) / len(approaches) if approaches else None,
        "failed_episodes": len(approaches),
    }


def main():
    """Print the behavior measures and visible-target rate for each result file (needs the distance matrix).

    Example: python -m evaluation.behavior_stats evaluation/results/test500_ppo_b50.json
    """
    parser = argparse.ArgumentParser(description="Agent behavior on saved evaluation results (report Table 5).")
    parser.add_argument("results", type=Path, nargs="+", help="Evaluation result files.")
    parser.add_argument("--articles", type=Path, default=ROOT / "data/processed/articles.json")
    args = parser.parse_args()
    env = WikiGameEnv(args.articles, reward="progress")
    for path in args.results:
        results = json.loads(path.read_text(encoding="utf-8"))
        stats = behavior(results["episodes"], env.shortest_distance)
        audit = results.get("route_audit", {})
        audit = audit.get("summary", audit)
        print(f"\n{path.name}")
        for key, value in stats.items():
            print(f"  {key:>26}: {value:.3f}" if isinstance(value, float) else f"  {key:>26}: {value}")
        if "target_clicked_count" in audit:
            print(f"  {'visible_target_taken':>26}: {audit['target_clicked_count']}/{audit['direct_target_opportunities']}")


if __name__ == "__main__":
    main()

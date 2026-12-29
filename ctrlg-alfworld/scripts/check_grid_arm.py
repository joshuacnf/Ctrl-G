"""Verify a completed grid task and compute diagnostics from its saved decisions."""

import argparse
import json
from pathlib import Path


def check_summary(summary, condition, episodes, state_alpha, action_alpha, prefix_limit):
    guided = condition == "state_ctrlg"
    masked = condition != "state_prompt"
    metrics = summary["metrics"]
    if summary["condition"] != condition or metrics["episodes"] != episodes or not metrics["actions"]:
        raise ValueError("Wrong condition or incomplete grid evaluation")
    if summary["factors"] != dict(use_state=True, use_state_dfa=masked, use_action_dfa=masked, use_hmm=guided):
        raise ValueError("Unexpected masking or HMM configuration")
    if (bool(summary["hmm_sha256"]) != guided
            or summary["hmm_sha256"] != summary["server_runtime"].get("hmm_sha256")):
        raise ValueError("Unexpected or mismatched HMM checkpoint")
    if summary["max_hmm_prefix_tokens"] != (prefix_limit if guided else None):
        raise ValueError("Unexpected action prefix limit")
    for phase, alpha, rate in (("state", state_alpha, "state_hmm_applied_rate"),
                               ("action", action_alpha, "hmm_applied_rate")):
        enabled = guided and (phase == "state" or prefix_limit != 0)
        if summary[phase + "_hmm_alpha"] != (alpha if enabled else None):
            raise ValueError(f"Unexpected {phase} guidance strength")
        # A positive cap allows individual long action prefixes to fall back to masking.
        if enabled and phase == "action" and prefix_limit:
            continue
        if metrics[rate] != int(enabled):
            raise ValueError(f"Unexpected {phase} guidance rate")


def state_diagnostics(trace, metrics):
    episodes = steps = mismatches = repeats = inadmissible_opens = 0
    for line in trace:
        episodes += 1
        previous = "none"
        for step in json.loads(line)["steps"]:
            steps += 1
            mismatches += step["state_fields"].get("previous_action") != previous
            repeats += step["action"] == previous
            if "open_declared_closed_receptacle" in step["activated_policies"]:
                inadmissible_opens += step["action"].startswith("open ") and not step["action_was_admissible"]
            previous = step["action"]
    if (episodes, steps) != (metrics["episodes"], metrics["actions"]):
        raise ValueError("Trace and summary counts disagree")
    return {
        "episodes": episodes, "steps": steps,
        "previous_action_mismatches": mismatches,
        "consecutive_repeats": repeats,
        "inadmissible_forced_opens": inadmissible_opens,
        "inadmissible_actions": steps - metrics["admissible_actions"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("condition", choices=["state_ctrlg", "state_prompt", "state_mask"])
    parser.add_argument("episodes", type=int)
    parser.add_argument("state_alpha", type=float)
    parser.add_argument("action_alpha", type=float)
    parser.add_argument("prefix_limit", type=lambda s: int(s) if s else None)
    args = parser.parse_args()
    summary = json.loads((args.output / f"summary_{args.condition}.json").read_text())
    check_summary(summary, args.condition, args.episodes, args.state_alpha, args.action_alpha, args.prefix_limit)
    metrics = summary["metrics"]
    if args.condition != "state_prompt":
        with (args.output / f"eval_{args.condition}.jsonl").open() as trace:
            diagnostics = state_diagnostics(trace, metrics)
        with (args.output / "state_diagnostics.json").open("x") as output:
            json.dump(diagnostics, output, indent=2)
    print(f"{args.condition} solved {metrics['successes']}/{args.episodes} "
          f"in {metrics['actions'] / args.episodes:.2f} mean steps")


if __name__ == "__main__":
    main()

from time import perf_counter

from training import trainer
from training.trainer import check_token_ratios, prepare_update, run_epochs, token_epoch

SETTINGS = {
    "algorithm": "constrained_token_grpo",
    "advantage_divisor": "max(population_std, min_advantage_std)",
    "loss_normalization": "mean_branch_tokens_per_route_then_mean_all_routes",
}


def grpo_update(policy, groups, optimizer, clip_range=0.2, max_grad_norm=1.0, atol=1e-4,
                *, check_post_update=True, min_advantage_std=None, update_epochs=1):
    """Clipped token-ratio update where every decision token of a route shares its group advantage.

    A route's advantage is its return relative to the other routes for the same task
    (group_advantages). The first epoch runs on-policy, so every recorded behavior
    probability must be reproduced within atol before the first optimizer step. With
    update_epochs > 1, each later epoch takes one more clipped step on the same batch.

    Keep all weights fixed throughout collection and first-epoch gradient
    accumulation. Training mode activates non-reentrant layer checkpointing; Qwen
    and adapter dropout must both be zero. Rollouts and post-update checks run in
    evaluation mode.
    """
    started = perf_counter()
    trainable, rows, active, result = prepare_update(
        policy, groups, optimizer, clip_range, max_grad_norm, update_epochs, min_advantage_std)
    if not active:
        result["skip_reason"] = "No nonzero advantages with trainable token choices."
        return result
    routes = [(episode, [advantage] * len(episode["steps"]), count) for episode, advantage, count in active]
    try:
        run_epochs(policy, optimizer, trainable, result,
                   lambda epoch, check_atol: token_epoch(policy, routes, len(rows), clip_range, check_atol,
                                                         f"GRPO epoch {epoch} gradients"),
                   update_epochs, max_grad_norm, atol, "token")
        result["timings"]["gradient_seconds"] = perf_counter() - started
        if check_post_update and result["optimizer_step_applied"]:
            check_token_ratios(policy, routes, clip_range, result)
        return result
    finally:
        optimizer.zero_grad(set_to_none=True)
        policy.model.eval()


def main():
    """Train GRPO from the command line; see README.md for the commands."""
    trainer.main("grpo", grpo_update, SETTINGS)


if __name__ == "__main__":
    main()

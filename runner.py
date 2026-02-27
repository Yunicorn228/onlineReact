"""
OnlineReact: vanilla and bandit ReAct on HotpotQA.
Modes: vanilla | vanilla_bandit | ucb | eps_greedy | finetune
"""

import argparse
import ast
import json
import os
import random
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument("--mode", default="vanilla", choices=["vanilla", "vanilla_bandit", "ucb", "eps_greedy", "finetune"])
parser.add_argument("--model", default="Qwen/Qwen3-4B")
parser.add_argument("--cuda", default="0")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--num_samples", type=int, default=1000)
parser.add_argument("--max_steps", type=int, default=7)
parser.add_argument("--max_new_tokens", type=int, default=256)
# Bandit
parser.add_argument("--alpha", type=float, default=1.0)
parser.add_argument("--epsilon", type=float, default=0.1)
parser.add_argument("--eps_lr", type=float, default=0.001)
parser.add_argument("--warm_start_steps", type=int, default=20)
parser.add_argument("--no_update", action="store_true")
# Finetune
parser.add_argument("--ft_lr", type=float, default=1e-5)
parser.add_argument("--no_wandb", action="store_true")
args = parser.parse_args()

os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda

import numpy as np
import torch as _torch
_torch.backends.cudnn.deterministic = True
_torch.backends.cudnn.benchmark = False

# Execution root: script dir (works when OnlineReact is deployed as root)
_DIR = os.path.dirname(os.path.abspath(__file__))
_PARENT = os.path.dirname(_DIR)
for p in (_DIR, os.path.join(_DIR, "React"), os.path.join(_PARENT, "React")):
    if p not in sys.path and os.path.exists(p):
        sys.path.insert(0, p)

ACTION_NAMES = ["Search", "Lookup", "Finish"]

# Load prompts (always under execution root)
with open(os.path.join(_DIR, "prompts", "prompts_naive.json")) as f:
    prompt_dict = json.load(f)
BASE_PROMPT = (
    "Solve a question answering task with interleaving Thought, Action, Observation steps. "
    "Thought can reason about the current situation, and Action can be three types: \n"
    "(1) Search[entity], (2) Lookup[keyword], (3) Finish[answer].\n"
    "Here are some examples.\n" + prompt_dict["webthink_simple6"]
)

from llm import generate, get_action_embeddings, get_action_logits_from_context, get_action_position_hidden_state, get_hidden_size, get_action_token_ids, finetune_last_layer, get_model, DEFAULT_MODEL
from env_set_up import env, step

# Override default model
import llm as llm_mod
llm_mod.DEFAULT_MODEL = args.model


def _parse_first_similar(obs):
    start = obs.find("Similar: ")
    if start == -1:
        return None
    start += 9
    if start >= len(obs) or obs[start] != "[":
        return None
    depth, pos = 1, start + 1
    while pos < len(obs) and depth > 0:
        if obs[pos] == "[":
            depth += 1
        elif obs[pos] == "]":
            depth -= 1
        pos += 1
    try:
        lst = ast.literal_eval(obs[start : pos - 1])
        return lst[0] if lst else None
    except (ValueError, SyntaxError):
        return None


def _parse_action(line):
    line = line.strip().split("\n")[0]
    for name in ACTION_NAMES:
        p = name + "["
        if line.startswith(p) and line.endswith("]"):
            return (name, line[len(p):-1])
    return None


def _format_hparam_value(value):
    if isinstance(value, float):
        text = f"{value:g}"
    else:
        text = str(value)
    return text.replace("-", "m").replace(".", "p")


def _build_run_tag():
    if args.mode == "ucb":
        parts = [
            args.mode,
            f"alpha{_format_hparam_value(args.alpha)}",
            f"warm{args.warm_start_steps}",
            f"upd{0 if args.no_update else 1}",
        ]
    elif args.mode == "eps_greedy":
        parts = [
            args.mode,
            f"eps{_format_hparam_value(args.epsilon)}",
            f"lr{_format_hparam_value(args.eps_lr)}",
            f"warm{args.warm_start_steps}",
            f"upd{0 if args.no_update else 1}",
        ]
    elif args.mode == "finetune":
        parts = [
            args.mode,
            f"ftlr{_format_hparam_value(args.ft_lr)}",
            f"upd{0 if args.no_update else 1}",
        ]
    elif args.mode == "vanilla_bandit":
        parts = [args.mode, "default"]
    else:
        parts = [args.mode, "default"]
    return "_".join(parts)


# Policy setup: context = action-position hidden state from LLM (no projection)
policy = None
action_token_ids = None
if args.mode == "finetune":
    action_token_ids = get_action_token_ids(ACTION_NAMES)
if args.mode in ("ucb", "eps_greedy"):
    context_dim = get_hidden_size()
    arm_embs = get_action_embeddings(ACTION_NAMES)
    _model, _ = get_model()
    policy_device = next(_model.parameters()).device
    if args.mode == "ucb":
        from policy import LinUCB
        policy = LinUCB(n_arms=3, context_dim=context_dim, alpha=args.alpha, arm_embeddings=arm_embs, device=policy_device)
    else:
        from policy import EpsilonGreedy
        policy = EpsilonGreedy(n_arms=3, context_dim=context_dim, arm_embeddings=arm_embs, epsilon=args.epsilon, lr=args.eps_lr, device=policy_device)

# Force model load in ALL modes so that from_pretrained() RNG consumption
# (model weight init, CUDA context setup) happens before the seed reset below.
# Without this, vanilla would load the model lazily on first generate() call,
# making the torch/CUDA RNG state differ from bandit modes at episode start.
get_model()


def _seed_everything(seed):
    """Reset all RNGs to a known state."""
    random.seed(seed)
    np.random.seed(seed)
    _torch.manual_seed(seed)
    if _torch.cuda.is_available():
        _torch.cuda.manual_seed_all(seed)


# Seed AFTER all initialisation (model load, env creation, policy init) so
# every mode starts the episode loop from the exact same RNG state.
_seed_everything(args.seed)


_global_bandit_steps = 0  # persists across episodes for warm-start counting


def webthink(idx, to_print=True):
    global _global_bandit_steps
    question = env.reset(idx=idx)
    if to_print:
        print(idx, question)
    prompt = BASE_PROMPT + question + "\n"
    n_calls, page_loaded, recent_steps, trajectory = 0, False, [], []
    trajectory_steps = []
    warm = args.warm_start_steps if args.mode in ("ucb", "eps_greedy") else 0

    finetune_prefixes = []
    finetune_arms = []

    for i in range(1, args.max_steps + 1):
        n_calls += 1
        use_vanilla = args.mode == "vanilla" or args.mode == "finetune" or (args.mode in ("ucb", "eps_greedy") and _global_bandit_steps < warm)
        use_bandit_action = args.mode == "vanilla_bandit" or (args.mode in ("ucb", "eps_greedy") and not use_vanilla)

        if use_vanilla:
            out = generate(prompt + f"Thought {i}:", stop=[f"\nObservation {i}:"], max_new_tokens=args.max_new_tokens)
            try:
                thought, action = out.split(f"\nAction {i}: ", 1)
                thought, action = thought.strip(), action.split("\n")[0].strip()
            except ValueError:
                thought = out.strip().split("\n")[0]
                action = "Finish[unknown]"
            parsed = _parse_action(action)
            if parsed:
                action_type, arg = parsed
                arm = ACTION_NAMES.index(action_type)
            else:
                arm, action_type, arg = 2, "Finish", action.split("[")[-1].rstrip("]") if "[" in action else "unknown"
                action = f"Finish[{arg}]"
            if args.mode == "finetune":
                prefix = prompt + f"Thought {i}: {thought}\nAction {i}: "
                finetune_prefixes.append(prefix)
                finetune_arms.append(arm)
        elif use_bandit_action:
            thought = generate(prompt + f"Thought {i}:", stop=["\nAction"], max_new_tokens=256).strip().split("\n")[0]
            prefix = prompt + f"Thought {i}: {thought}\nAction {i}: "
            ctx = get_action_position_hidden_state(prefix)
            if args.mode == "vanilla_bandit":
                logits = get_action_logits_from_context(ctx, ACTION_NAMES)
                arm = int(max(range(len(ACTION_NAMES)), key=lambda a: logits[a]))
            else:
                arm, _ = policy.select_arm(ctx)
            action_type = ACTION_NAMES[arm]
            arg = generate(
                prompt + f"Thought {i}: {thought}\nAction {i}: {action_type}[",
                stop=["]"], max_new_tokens=24,
            ).strip().split("\n")[0].split("]")[0]
            action = f"{action_type}[{arg}]"

        if action_type == "Search":
            page_loaded = True

        obs, r, done, info = step(env, action[0].lower() + action[1:])
        obs = obs.replace("\\n", "")
        if action_type == "Search" and "Similar:" in obs:
            first = _parse_first_similar(obs)
            if first:
                obs, r, done, info = step(env, "search[" + first + "]")
                obs = obs.replace("\\n", "")

        if args.mode in ("ucb", "eps_greedy") and not args.no_update:
            _global_bandit_steps += 1
            if not use_vanilla:
                trajectory.append((arm, ctx))

        recent_steps.append(f"Action {i}: {action}\nObservation {i}: {obs}")
        trajectory_steps.append(
            {
                "step": i,
                "thought": thought,
                "action": action,
                "action_type": action_type,
                "action_arg": arg,
                "observation": obs,
                "done": done,
                "reward": r,
            }
        )
        prompt += f"Thought {i}: {thought}\nAction {i}: {action}\nObservation {i}: {obs}\n"
        if to_print:
            print(f"Thought {i}: {thought}\nAction {i}: {action}\nObservation {i}: {obs}\n")
        if done:
            break

    if not done:
        obs, r, done, info = step(env, "finish[]")
        trajectory_steps.append(
            {
                "step": len(trajectory_steps) + 1,
                "thought": None,
                "action": "Finish[]",
                "action_type": "Finish",
                "action_arg": "",
                "observation": obs.replace("\\n", ""),
                "done": done,
                "reward": r,
                "forced_finish": True,
            }
        )

    final_r = info.get("f1", 0)
    if args.mode in ("ucb", "eps_greedy") and not args.no_update and trajectory:
        for arm, ctx in trajectory:
            policy.update(arm, ctx, final_r)
    if args.mode == "finetune" and not args.no_update and finetune_prefixes:
        finetune_last_layer(
            finetune_prefixes,
            [action_token_ids[a] for a in finetune_arms],
            final_r,
            lr=args.ft_lr,
        )

    info.update(
        {
            "n_calls": n_calls,
            "traj": prompt,
            "trajectory_steps": trajectory_steps,
            "recent_steps": recent_steps,
            "page_loaded": page_loaded,
        }
    )
    return final_r, info


# Main
if not args.no_wandb:
    import wandb
    wandb.init(project="c2s", name=f"onlinereact-{args.mode}", config=vars(args))

idxs = list(range(7405))
random.Random(args.seed).shuffle(idxs)
rs, f1s, t0 = [], [], time.time()
run_tag = _build_run_tag()
rewards_file = os.path.join(_DIR, "logs", f"{run_tag}_rewards.jsonl")
trajectories_file = os.path.join(_DIR, "logs", f"{run_tag}_trajectories.jsonl")
os.makedirs(os.path.dirname(rewards_file), exist_ok=True)
open(rewards_file, "w").close()  # truncate for fresh run
open(trajectories_file, "w").close()  # truncate for fresh run

for i in idxs[: args.num_samples]:
    episode_reward, info = webthink(i)
    rs.append(info["em"])
    f1s.append(info["f1"])
    n = len(rs)
    avg_em = sum(rs) / n
    avg_f1 = sum(f1s) / n
    with open(rewards_file, "a") as f:
        f.write(json.dumps({"ep": n, "avg_em": avg_em, "avg_f1": avg_f1}) + "\n")
        f.flush()
    episode_log = {
        "ep": n,
        "mode": args.mode,
        "run_tag": run_tag,
        "model": args.model,
        "sample_idx": i,
        "question_idx": info.get("question_idx"),
        "question": info.get("question"),
        "pred_answer": info.get("answer"),
        "gt_answer": info.get("gt_answer"),
        "feedback": {
            "reward": info.get("reward", episode_reward),
            "em": info.get("em"),
            "f1": info.get("f1"),
        },
        "n_calls": info.get("n_calls"),
        "page_loaded": info.get("page_loaded"),
        "steps": info.get("trajectory_steps", []),
        "recent_steps_text": info.get("recent_steps", []),
        "full_prompt_trajectory": info.get("traj"),
        "avg_metrics_after_episode": {"avg_em": avg_em, "avg_f1": avg_f1},
        "env_info": info,
    }
    with open(trajectories_file, "a") as f:
        f.write(json.dumps(episode_log, default=str) + "\n")
        f.flush()
    if not args.no_wandb:
        log_dict = {
            "ep": n,
            "avg_em": avg_em,
            "avg_f1": avg_f1,
            "episode_em": info["em"],
            "episode_f1": info["f1"],
            "n_calls": info.get("n_calls", 0),
            "avg_time_per_sample": (time.time() - t0) / n,
        }
        if args.mode in ("ucb", "eps_greedy") and policy:
            for a_idx, a_name in enumerate(ACTION_NAMES):
                log_dict[f"arm_count_{a_name}"] = int(policy.arm_counts[a_idx])
        wandb.log(log_dict)
    print(f"EM: {sum(rs)}/{n} = {avg_em:.4f} | F1: {avg_f1:.4f}")
    if args.mode in ("ucb", "eps_greedy") and policy:
        print(f"Arm counts: {policy.arm_counts}")

if not args.no_wandb and rs:
    wandb.run.summary.update({"avg_em": sum(rs) / len(rs), "avg_f1": sum(f1s) / len(f1s)})
    wandb.finish()

"""
OnlineReact - ToolBench runner.
Contextual bandit for tool selection with 34 arms, per-step GT reward,
arm masking.  Modes: vanilla | vanilla_bandit | ucb | eps_greedy
"""

import argparse, json, os, random, sys, time

parser = argparse.ArgumentParser()
parser.add_argument("--mode", default="vanilla",
                    choices=["vanilla", "vanilla_bandit", "ucb", "eps_greedy"])
parser.add_argument("--model", default="Qwen/Qwen3-4B")
parser.add_argument("--cuda", default="0")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--num_samples", type=int, default=220)
parser.add_argument("--extra_steps", type=int, default=3)
parser.add_argument("--max_select_per_tool", type=int, default=1)
parser.add_argument("--max_new_tokens", type=int, default=64)
parser.add_argument("--alpha", type=float, default=1.0)
parser.add_argument("--epsilon", type=float, default=0.1)
parser.add_argument("--eps_lr", type=float, default=0.001)
parser.add_argument("--warm_start_steps", type=int, default=0)
parser.add_argument("--no_update", action="store_true")
parser.add_argument("--neutral", action="store_true")
parser.add_argument("--no_wandb", action="store_true")
args = parser.parse_args()

os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda

import numpy as np
import torch as _torch
_torch.backends.cudnn.deterministic = True
_torch.backends.cudnn.benchmark = False

_DIR = os.path.dirname(os.path.abspath(__file__))
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

# ---- data & prompts ----
from toolbench_wrapper import ToolBenchDataset, ToolBenchEpisode

dataset = ToolBenchDataset(data_dir=os.path.join(_DIR, "data", "toolbench"),
                          neutral=args.neutral)
ACTION_NAMES = list(dataset.tool_names)
N_ARMS = len(ACTION_NAMES)

_prompt_file = ("prompts_toolbench_neutral.json" if args.neutral
                else "prompts_toolbench.json")
with open(os.path.join(_DIR, "prompts", _prompt_file)) as f:
    prompt_dict = json.load(f)
BASE_PROMPT = prompt_dict["system"] + prompt_dict["examples"]
TASK_PREFIX = prompt_dict["task_prefix"]

# ---- LLM & policy ----
from llm import (generate, get_action_embeddings,
                 get_action_logits_from_context,
                 get_action_position_hidden_state,
                 get_hidden_size, get_model)
import llm as llm_mod
llm_mod.DEFAULT_MODEL = args.model

policy = None
if args.mode in ("ucb", "eps_greedy"):
    context_dim = get_hidden_size()
    arm_embs = get_action_embeddings(ACTION_NAMES)
    _model, _ = get_model()
    policy_device = next(_model.parameters()).device
    if args.mode == "ucb":
        from policy import LinUCB
        policy = LinUCB(
            n_arms=N_ARMS, context_dim=context_dim,
            alpha=args.alpha, arm_embeddings=arm_embs,
            device=policy_device)
    else:
        from policy import EpsilonGreedy
        policy = EpsilonGreedy(
            n_arms=N_ARMS, context_dim=context_dim,
            arm_embeddings=arm_embs, epsilon=args.epsilon,
            lr=args.eps_lr, device=policy_device)

get_model()


def _seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    _torch.manual_seed(seed)
    if _torch.cuda.is_available():
        _torch.cuda.manual_seed_all(seed)

_seed_everything(args.seed)

_global_bandit_steps = 0

# ---- fuzzy tool matching ----
_TOOL_LOWER = {name.lower(): name for name in ACTION_NAMES}

def _match_tool(text):
    text = text.strip()
    if text in ACTION_NAMES:
        return text
    low = text.lower()
    if low in _TOOL_LOWER:
        return _TOOL_LOWER[low]
    for name in ACTION_NAMES:
        if name.lower() in low or low in name.lower():
            return name
    return None


# ---- episode ----
def toolbench_episode(sample_idx, to_print=True):
    global _global_bandit_steps
    sample = dataset[sample_idx]
    task_text = sample["prompt"]
    gt_tools = sample["gt_tools"]
    ep = ToolBenchEpisode(gt_tools, ACTION_NAMES,
                          max_select_per_tool=args.max_select_per_tool)
    max_steps = sum(gt_tools.values()) + args.extra_steps
    warm = args.warm_start_steps if args.mode in ("ucb", "eps_greedy") else 0
    prompt = BASE_PROMPT + TASK_PREFIX + task_text + "\n"
    trajectory_steps = []

    if to_print:
        print(f"[{sample_idx}] Task: {task_text}")
        print(f"     GT ({sum(gt_tools.values())}): {dict(gt_tools)}")

    for i in range(1, max_steps + 1):
        use_vanilla = (
            args.mode == "vanilla"
            or (args.mode in ("ucb", "eps_greedy")
                and _global_bandit_steps < warm))
        use_bandit = (
            args.mode == "vanilla_bandit"
            or (args.mode in ("ucb", "eps_greedy") and not use_vanilla))

        thought_prefix = prompt + f"Thought {i}:"
        ctx = None
        thought = ""

        if use_vanilla:
            out = generate(
                thought_prefix,
                stop=[f"\nObservation {i}:", "\nObservation"],
                max_new_tokens=args.max_new_tokens)
            try:
                thought, action_text = out.split(f"\nAction {i}:", 1)
                thought = thought.strip()
                action_text = action_text.strip().split("\n")[0]
            except ValueError:
                thought = out.strip().split("\n")[0]
                action_text = ""
            tool_name = _match_tool(action_text.split("(")[0])
            if tool_name is None:
                tool_name = ACTION_NAMES[0]
            arm = ACTION_NAMES.index(tool_name)

        elif use_bandit:
            thought = generate(
                thought_prefix, stop=["\nAction"],
                max_new_tokens=args.max_new_tokens
            ).strip().split("\n")[0]
            prefix = prompt + f"Thought {i}: {thought}\nAction {i}: "
            ctx = get_action_position_hidden_state(prefix)
            valid = ep.valid_arms()
            if not valid:
                valid = list(range(N_ARMS))

            if args.mode == "vanilla_bandit":
                logits = get_action_logits_from_context(ctx, ACTION_NAMES)
                masked = [
                    (logits[a] if a in valid else float("-inf"))
                    for a in range(N_ARMS)]
                arm = int(max(range(N_ARMS), key=lambda a: masked[a]))
            else:
                arm, _ = policy.select_arm(ctx, valid_arms=valid)
            tool_name = ACTION_NAMES[arm]

        reward = ep.step(tool_name)

        if args.mode in ("ucb", "eps_greedy") and not args.no_update:
            _global_bandit_steps += 1
            if not use_vanilla and ctx is not None:
                policy.update(arm, ctx, reward)

        trajectory_steps.append({
            "step": i, "thought": thought,
            "tool": tool_name, "arm": arm, "reward": reward,
        })
        prompt += f"Thought {i}: {thought}\nAction {i}: {tool_name}\n"

        if to_print:
            tag = "HIT" if reward > 0 else "miss"
            print(f"  Thought {i}: {thought}")
            print(f"  Action {i}: {tool_name}  [{tag}]")
        if not ep.valid_arms():
            break

    metrics = ep.metrics()
    if to_print:
        print(f"  => recall={metrics['recall']:.3f}  "
              f"prec={metrics['precision']:.3f}  "
              f"f1={metrics['f1']:.3f}")

    return {
        "metrics": metrics, "gt_tools": dict(gt_tools),
        "selected": ep.selected, "trajectory_steps": trajectory_steps,
        "task": task_text, "source": sample["source"],
        "sample_idx": sample_idx,
    }


# ---- run tag ----
def _fmt(v):
    t = f"{v:g}" if isinstance(v, float) else str(v)
    return t.replace("-", "m").replace(".", "p")

def _build_run_tag():
    if args.mode == "ucb":
        p = ["tb", args.mode, f"a{_fmt(args.alpha)}",
             f"w{args.warm_start_steps}"]
    elif args.mode == "eps_greedy":
        p = ["tb", args.mode, f"e{_fmt(args.epsilon)}",
             f"lr{_fmt(args.eps_lr)}",
             f"w{args.warm_start_steps}"]
    elif args.mode == "vanilla_bandit":
        p = ["tb", args.mode]
    else:
        p = ["tb", args.mode]
    if args.neutral:
        p.append("neutral")
    if args.no_update:
        p.append("noupd")
    return "_".join(p)


# ---- main loop ----
if not args.no_wandb:
    import wandb
    wandb.init(project="c2s-toolbench",
               name=f"tb-{args.mode}", config=vars(args))

def _build_epoch_indices(n_samples, dataset_size, seed):
    """Yield sample indices, reshuffling each epoch."""
    rng = random.Random(seed)
    yielded = 0
    while yielded < n_samples:
        epoch_idxs = list(range(dataset_size))
        rng.shuffle(epoch_idxs)
        for idx in epoch_idxs:
            if yielded >= n_samples:
                return
            yield idx
            yielded += 1

n_samples = args.num_samples
recalls, precisions, f1s = [], [], []
t0 = time.time()
run_tag = _build_run_tag()
rewards_path = os.path.join(_DIR, "logs", f"{run_tag}_rewards.jsonl")
traj_path = os.path.join(_DIR, "logs", f"{run_tag}_trajectories.jsonl")
os.makedirs(os.path.dirname(rewards_path), exist_ok=True)
open(rewards_path, "w").close()
open(traj_path, "w").close()

for ep_num, idx in enumerate(_build_epoch_indices(n_samples, len(dataset), args.seed), 1):
    info = toolbench_episode(idx)
    m = info["metrics"]
    recalls.append(m["recall"])
    precisions.append(m["precision"])
    f1s.append(m["f1"])
    avg_r = sum(recalls) / ep_num
    avg_p = sum(precisions) / ep_num
    avg_f = sum(f1s) / ep_num

    with open(rewards_path, "a") as fh:
        fh.write(json.dumps({
            "ep": ep_num, "avg_recall": avg_r,
            "avg_precision": avg_p, "avg_f1": avg_f}) + "\n")
        fh.flush()

    ep_log = {
        "ep": ep_num, "mode": args.mode,
        "run_tag": run_tag, "model": args.model,
        "sample_idx": info["sample_idx"],
        "task": info["task"], "source": info["source"],
        "gt_tools": info["gt_tools"],
        "selected": info["selected"],
        "metrics": info["metrics"],
        "steps": info["trajectory_steps"],
        "avg_metrics": {"avg_recall": avg_r,
                        "avg_precision": avg_p,
                        "avg_f1": avg_f},
    }
    with open(traj_path, "a") as fh:
        fh.write(json.dumps(ep_log, default=str) + "\n")
        fh.flush()

    if not args.no_wandb:
        ld = {"ep": ep_num, "avg_recall": avg_r,
              "avg_precision": avg_p, "avg_f1": avg_f,
              "episode_recall": m["recall"],
              "episode_f1": m["f1"],
              "avg_time": (time.time() - t0) / ep_num}
        if policy:
            for ai, an in enumerate(ACTION_NAMES):
                if policy.arm_counts[ai] > 0:
                    ld[f"arm_{an}"] = int(policy.arm_counts[ai])
        wandb.log(ld)

    print(f"[ep {ep_num}/{n_samples}] "
          f"recall={avg_r:.4f}  prec={avg_p:.4f}  f1={avg_f:.4f}")
    if policy:
        top = sorted(range(N_ARMS),
                     key=lambda a: -policy.arm_counts[a])[:5]
        print("  Top arms: " + str(
            [(ACTION_NAMES[a], int(policy.arm_counts[a]))
             for a in top]))

if not args.no_wandb and recalls:
    wandb.run.summary.update({
        "avg_recall": sum(recalls) / len(recalls),
        "avg_precision": sum(precisions) / len(precisions),
        "avg_f1": sum(f1s) / len(f1s)})
    wandb.finish()

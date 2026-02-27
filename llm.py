"""LLM wrapper for OnlineReact. Default: Qwen2.5-3B (use Qwen/Qwen3-4B-Instruct-2507 for Qwen3)."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL = "Qwen/Qwen3-4B"

_tokenizer = None
_model = None
_model_name = None


def get_model(model_name: str = DEFAULT_MODEL):
    global _tokenizer, _model, _model_name
    if _model is None or _model_name != model_name:
        _model_name = model_name
        _tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        _model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True
        )
    return _model, _tokenizer


def _device(model):
    """Device of model (works with device_map='auto')."""
    return next(model.parameters()).device


def generate(prompt: str, stop=None, max_new_tokens=100, temperature=0.1, model_name: str = DEFAULT_MODEL):
    model, tokenizer = get_model(model_name)
    stop = stop or ["\n"]
    inputs = tokenizer(prompt, return_tensors="pt").to(_device(model))
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=temperature if temperature > 0 else 1.0,
            top_p=1.0,
            pad_token_id=tokenizer.eos_token_id,
        )
    text = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    for s in stop:
        if s in text:
            text = text.split(s)[0]
            break
    return text


def get_action_embeddings(action_names: list[str], model_name: str = DEFAULT_MODEL):
    """Word embeddings for action prefixes ('Search','Lookup','Finish') from the LLM embedding layer."""
    model, tokenizer = get_model(model_name)
    embs = model.get_input_embeddings()
    device = next(model.parameters()).device
    vectors = []
    for name in action_names:
        ids = tokenizer.encode(name, add_special_tokens=False)
        if not ids:
            ids = tokenizer.encode(" ", add_special_tokens=False)
        vec = embs(torch.tensor(ids, device=device)).mean(dim=0).detach().float().cpu().numpy()
        vectors.append(vec)
    return vectors


def get_hidden_size(model_name: str = DEFAULT_MODEL) -> int:
    model, _ = get_model(model_name)
    return model.config.hidden_size


def get_action_position_hidden_state(prefix: str, model_name: str = DEFAULT_MODEL):
    """Hidden state at the last token (action word position) from LLM forward pass."""
    model, tokenizer = get_model(model_name)
    inp = tokenizer(prefix, return_tensors="pt", truncation=True, max_length=4096).to(_device(model))
    with torch.no_grad():
        out = model(**inp, output_hidden_states=True, use_cache=False)
    return out.hidden_states[-1][0, -1].float().cpu().numpy()


def get_action_token_ids(action_names: list[str], model_name: str = DEFAULT_MODEL):
    """Token id for first token of each action (e.g. 'Search' -> id)."""
    _, tokenizer = get_model(model_name)
    return [tokenizer.encode(n, add_special_tokens=False)[0] if tokenizer.encode(n, add_special_tokens=False) else 0 for n in action_names]


def get_action_logits_from_context(ctx, action_names: list[str], model_name: str = DEFAULT_MODEL):
    """Logits for action tokens given hidden state ctx (from get_action_position_hidden_state).
    Uses lm_head: logit[a] = lm_head.weight[action_id[a]] @ ctx. Reuses same ctx as UCB/EpsilonGreedy."""
    model, _ = get_model(model_name)
    action_ids = get_action_token_ids(action_names, model_name)
    device = _device(model)
    ctx_t = torch.as_tensor(ctx, dtype=model.lm_head.weight.dtype, device=device).flatten()
    logits = []
    for aid in action_ids:
        logit = (model.lm_head.weight[aid] @ ctx_t).float().item()
        logits.append(logit)
    return logits


def finetune_last_layer(prompt_prefixes: list[str], action_indices: list[int], reward: float, model_name: str = DEFAULT_MODEL, lr: float = 1e-5):
    """Memory-light policy update with frozen backbone and lm_head row updates only."""
    if not prompt_prefixes or not action_indices:
        return
    model, tokenizer = get_model(model_name)
    # Explicitly freeze all params so we never build expensive grad graphs.
    for p in model.parameters():
        p.requires_grad = False
    device = _device(model)
    vocab_size = model.lm_head.weight.shape[0]
    if reward == 0:
        return

    # Row-wise update for chosen action token:
    # w_t <- w_t + lr * reward * (1 - p_t) * h
    # where h is final hidden state and p_t is softmax prob of token t.
    with torch.no_grad():
        for prefix, action_idx in zip(prompt_prefixes, action_indices):
            if action_idx < 0 or action_idx >= vocab_size:
                continue
            inp = tokenizer(prefix, return_tensors="pt", truncation=True, max_length=4096).to(device)
            out = model(**inp, output_hidden_states=True, use_cache=False)
            h = out.hidden_states[-1][0, -1].to(model.lm_head.weight.dtype)
            logits = torch.matmul(model.lm_head.weight, h).float()
            probs = torch.softmax(logits, dim=-1)
            p_action = probs[action_idx].item()
            scale = lr * reward * (1.0 - p_action)
            model.lm_head.weight[action_idx].add_(scale * h)

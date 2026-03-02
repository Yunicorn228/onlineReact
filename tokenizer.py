from transformers import AutoTokenizer

model_id = "Qwen/Qwen2.5-7B-Instruct"  # change to the Qwen checkpoint you use
tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)

vocab = tok.get_vocab()  # token -> id
size = max(vocab.values()) + 1

id_to_token = [""] * size
for t, i in vocab.items():
    id_to_token[i] = t

with open("qwen_tokens.tsv", "w", encoding="utf-8") as f:
    for i, t in enumerate(id_to_token):
        f.write(f"{i}\t{t!r}\n")  # !r makes invisible chars obvious

print("wrote", size, "tokens to qwen_tokens.tsv")
print("special tokens:", tok.all_special_tokens)

# nohup python runner_toolbench.py --mode vanilla --neutral --model Qwen/Qwen2.5-0.5B --num_samples 1540 --cuda 0 > mylog.out 2>&1 &
# nohup python runner_toolbench.py --mode ucb --alpha 0.1 --neutral --model Qwen/Qwen2.5-0.5B --num_samples 1540 --cuda 0 > mylog.out 2>&1 &
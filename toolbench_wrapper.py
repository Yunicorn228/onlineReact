"""ToolBench data loader.  No gym / environment needed – just GT tool sets and reward logic."""

import json
import os
from collections import Counter


class ToolBenchDataset:
    """Loads ToolBench test.jsonl and function_names.txt."""

    def __init__(self, data_dir="data/toolbench", neutral=False):
        orig_path = os.path.join(data_dir, "function_names.txt")
        data_path = os.path.join(data_dir, "test.jsonl")

        with open(orig_path) as f:
            orig_names = [l.strip() for l in f if l.strip()]

        self.name_map = None
        if neutral:
            neutral_path = os.path.join(data_dir, "function_names_neutral.txt")
            with open(neutral_path) as f:
                neutral_names = [l.strip() for l in f if l.strip()]
            self.name_map = dict(zip(orig_names, neutral_names))
            self.tool_names = neutral_names
        else:
            self.tool_names = orig_names

        self.samples = []
        with open(data_path) as f:
            for line in f:
                rec = json.loads(line.strip())
                gt_tools = self._parse_gt_tools(rec["completion"][0],
                                                self.name_map)
                self.samples.append({
                    "prompt": rec["prompt"],
                    "gt_tools": gt_tools,
                    "source": rec["source"],
                })

    @staticmethod
    def _parse_gt_tools(completion_str: str,
                        name_map: dict = None) -> Counter:
        """Extract tool names from a GT completion string and return as a Counter."""
        tools = Counter()
        for line in completion_str.split("\n"):
            line = line.strip()
            if not line:
                continue
            before_paren = line.split("(")[0]
            if "=" in before_paren:
                func_part = before_paren.split("=")[-1].strip()
            else:
                func_part = before_paren.strip()
            if func_part:
                if name_map and func_part in name_map:
                    func_part = name_map[func_part]
                tools[func_part] += 1
        return tools

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


class ToolBenchEpisode:
    """Tracks a single episode: GT remaining counter, selected tools, rewards."""

    def __init__(self, gt_tools: Counter, tool_names: list[str],
                 max_select_per_tool: int = 1):
        self.gt_remaining = Counter(gt_tools)
        self.gt_total = sum(gt_tools.values())
        self.tool_names = tool_names
        self.max_select = max_select_per_tool
        self.selected: list[str] = []
        self.selected_counts: Counter = Counter()
        self.rewards: list[float] = []

    def step(self, tool_name: str) -> float:
        """Record a tool selection and return immediate reward (1 or 0)."""
        reward = 0.0
        if self.gt_remaining[tool_name] > 0:
            reward = 1.0
            self.gt_remaining[tool_name] -= 1
        self.selected.append(tool_name)
        self.selected_counts[tool_name] += 1
        self.rewards.append(reward)
        return reward

    def valid_arms(self) -> list[int]:
        """Return indices of tools not yet exhausted by selection count.

        Uses only selection history -- no GT information is leaked.
        A tool is masked once it has been selected ``max_select`` times.
        """
        return [i for i, name in enumerate(self.tool_names)
                if self.selected_counts[name] < self.max_select]

    def metrics(self) -> dict:
        """Compute recall, precision, F1 over tool multisets."""
        hits = sum(self.rewards)
        recall = hits / self.gt_total if self.gt_total > 0 else 0.0
        precision = hits / len(self.selected) if self.selected else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) > 0 else 0.0)
        return {
            "recall": recall,
            "precision": precision,
            "f1": f1,
            "hits": int(hits),
            "gt_total": self.gt_total,
            "n_selected": len(self.selected),
        }

"""
Print the FULL generations of a model on a few validation problems (the official solver keeps only "#### N" for math),
to see how the model reasons, whether it calls the calculator tool, and where it loops. Exploration only.

    python -m scripts.inspect_generations --model sft:d12_baseline_s7_nochat_long --subset arithmetic -n 8
"""

import random
import argparse

import torch

from nanochat.common import compute_init, autodetect_device_type
from nanochat.checkpoint_manager import load_model_spec
from nanochat.inference import MeteredLM, load_solver_class
from tasks.eval_suite import load_suite, score_item, public_view
from scripts.evaluate import SOLVER, OFFICIAL_CONFIG

parser = argparse.ArgumentParser()
parser.add_argument("--model", type=str, required=True, help="model spec, e.g. sft:d12_baseline_s0_ref")
parser.add_argument("--subset", type=str, default="arithmetic", help="arithmetic | gsm8k_easy | python_math | mbpp_easy")
parser.add_argument("-n", type=int, default=8, help="number of problems")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--suite", type=str, default="data/val")
args = parser.parse_args()

_, _, _, _, device = compute_init(autodetect_device_type())
model, tokenizer, meta = load_model_spec(args.model, device, phase="eval")
solver = load_solver_class(SOLVER)({"policy": MeteredLM(model, tokenizer)}, OFFICIAL_CONFIG)

items = [it for it in load_suite(args.suite) if it["subset"] == args.subset]
items = random.Random(args.seed).sample(items, min(args.n, len(items)))
with torch.inference_mode():
    for item in items:
        text = solver.sample(public_view(item))[0]
        output = solver.aggregate_math([text]) if item["family"] == "math" else solver.select_code(item, [text])
        correct, _ = score_item(item, output)
        print("=" * 100)
        print(f"{item['id']} | correct={bool(correct)}")
        print("--- question:\n" + item["question"])
        print("--- generation:\n" + text)

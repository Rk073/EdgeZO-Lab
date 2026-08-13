"""Forward-only sparse ZO sanity check on a Hugging Face classifier.

This script never calls backward(). It perturbs a sparse subset of the final
classifier tensor and optimizes loss using two forward evaluations per step.
It is a small functional demonstration, not the final Edge LLM experiment.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from edgezo_lab.profiler import measure
from edgezo_lab.zo import SparseZOOptimizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="distilbert-base-uncased-finetuned-sst-2-english")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--max-coords", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--epsilon", type=float, default=1e-3)
    parser.add_argument("--out", default="results/hf_sparse_delta.npz")
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    texts = [
        "this tool is excellent and very useful",
        "the result is accurate and fast",
        "this is frustrating and unreliable",
        "the output is poor and incorrect",
        "I am happy with the system",
        "I dislike this broken behavior",
    ]
    labels = torch.tensor([1, 1, 0, 0, 1, 0], dtype=torch.long)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model)
    model.eval()
    batch = tokenizer(texts, return_tensors="pt", padding=True, truncation=True)

    # Pick the final 2D classifier-like tensor.
    candidate = None
    candidate_name = None
    for name, param in model.named_parameters():
        if param.ndim == 2 and ("classifier" in name or "score" in name):
            candidate = param
            candidate_name = name
    if candidate is None:
        raise RuntimeError("Could not find a classifier/score weight tensor")

    base = candidate.detach().cpu().numpy().reshape(-1).astype(np.float64)
    rng = np.random.default_rng(0)
    n = min(args.max_coords, base.size)
    coords = np.sort(rng.choice(base.size, size=n, replace=False))

    def set_vector(vec: np.ndarray) -> None:
        tensor = torch.as_tensor(vec.reshape(candidate.shape), dtype=candidate.dtype, device=candidate.device)
        with torch.no_grad():
            candidate.copy_(tensor)

    def objective(vec: np.ndarray) -> float:
        set_vector(vec)
        with torch.no_grad():
            out = model(**batch, labels=labels)
        return float(out.loss.detach().cpu())

    before = objective(base)
    opt = SparseZOOptimizer(coords, lr=args.lr, epsilon=args.epsilon, seed=42)
    with measure() as box:
        result = opt.run(base, objective, args.steps)
    after = objective(result.x)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        parameter_name=np.array(candidate_name),
        coords=coords,
        delta=(result.x - base)[coords],
        loss_before=np.array(before),
        loss_after=np.array(after),
    )

    print(f"parameter={candidate_name}")
    print(f"active_coords={len(coords)} / {base.size}")
    print(f"loss_before={before:.6f} loss_after={after:.6f}")
    print(f"measurement={box['measurement']}")
    print(f"saved={out_path}")


if __name__ == "__main__":
    main()

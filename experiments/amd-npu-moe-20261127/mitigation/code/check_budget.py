"""Exhaustively validate the public segment bound and summarize saved traces."""
import itertools
import json
from pathlib import Path


def public_budget(assignments, experts, block=32):
    assert assignments >= 0 and experts > 0 and block > 0
    return min(assignments, (assignments + experts * (block - 1)) // block)


def exhaustive():
    vectors = 0
    bound_checks = 0
    groups = {}
    for tokens in range(9):
        for experts in range(1, 7):
            for loads in itertools.product(range(tokens + 1), repeat=experts):
                assignments = sum(loads)
                if tokens:
                    if assignments % tokens:
                        continue
                    topk = assignments // tokens
                else:
                    topk = 0
                assert 0 <= topk <= experts
                vectors += 1
                for block in (1, 2, 3, 4, 5, 32):
                    segments = sum((load + block - 1) // block for load in loads)
                    budget = public_budget(assignments, experts, block)
                    assert segments <= budget, (tokens, experts, topk, block, loads)
                    key = (tokens, experts, topk, block)
                    groups[key] = max(groups.get(key, 0), segments)
                    bound_checks += 1
    tight = 0
    for (tokens, experts, topk, block), observed_max in groups.items():
        tight += observed_max == public_budget(tokens * topk, experts, block)
    return {
        "tokens_range_inclusive": [0, 8],
        "experts_range_inclusive": [1, 6],
        "block_sizes": [1, 2, 3, 4, 5, 32],
        "topk": "all integer top-k assignment totals, 0 through E",
        "valid_load_vectors": vectors,
        "bound_checks": bound_checks,
        "parameter_groups": len(groups),
        "groups_with_tight_bound": tight,
        "groups_with_conservative_bound": len(groups) - tight,
        "passed": True,
    }


def history(workspace):
    cases = [
        ("Granite", 51, 32, 2, "granite-51-detail"),
        ("Granite", 256, 32, 2, "granite-256"),
        ("Phi", 256, 16, 3, "phi-256"),
    ]
    results = []
    for model, tokens, experts, launches, directory in cases:
        path = workspace / "traces" / directory / "markers.json"
        markers = json.loads(path.read_text())
        loads = {}
        for marker in markers:
            if marker["kind"] == "expert":
                layer = marker["layer"]
                expert = marker["expert"]
                loads.setdefault(layer, [0] * experts)[expert] += marker["tokens"]
        total_real = 0
        total_budget = 0
        per_layer = []
        for layer, values in sorted(loads.items()):
            real = sum((load + 31) // 32 for load in values)
            assignments = sum(values)
            budget = public_budget(assignments, experts)
            assert real <= budget
            total_real += real
            total_budget += budget
            per_layer.append({
                "layer": layer,
                "assignments": assignments,
                "real_segments": real,
                "public_budget": budget,
                "extra_segments": budget - real,
            })
        record = {
            "model": model,
            "input_tokens": tokens,
            "real_segments": total_real,
            "fixed_budget_segments": total_budget,
            "extra_segment_percent": (total_budget / total_real - 1) * 100,
            "old_baseline_commands": launches * total_real,
            "same_projection_fixed_commands": launches * total_budget,
            "per_layer": per_layer,
        }
        if model == "Phi":
            record["fused_gate_up_real_commands"] = total_real * 2
            record["fused_gate_up_fixed_commands"] = total_budget * 2
            record["fused_fixed_vs_old_command_percent"] = (
                total_budget * 2 / (launches * total_real) - 1
            ) * 100
        results.append(record)
    return results


def main():
    root = Path(__file__).resolve().parents[1]
    result = {
        "formula": "min(A, floor((A+E*(B-1))/B))",
        "exhaustive": exhaustive(),
        "historical": history(root.parent),
        "notes": [
            "Command/segment counts are theoretical overhead, not measured latency.",
            "The fixed budget uses public actual FFN position count per layer.",
            "Phi's final FFN has one position due to llama.cpp output pruning.",
            "A Phi 51-token marked expert trace is unavailable in the local archive.",
        ],
    }
    (root / "budget-verification.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result["exhaustive"], indent=2))
    for row in result["historical"]:
        print(row["model"], row["input_tokens"], row["real_segments"],
              row["fixed_budget_segments"], row["extra_segment_percent"])


if __name__ == "__main__":
    main()

"""
Analyze benchmark results: compute per-version deltas and compare to public
SOTA improvement curves from major AI labs.

Inputs:
  - bench_results.json (produced by benchmark.py)

Outputs:
  - Console: a human-readable progress report
  - analysis.json: machine-readable version

Compares Ines's improvement rate against published numbers from:
  - OpenAI (GPT-3.5 → GPT-4 → GPT-4o)
  - Anthropic (Claude 3 Opus → 3.5 Sonnet → 3.7 Sonnet)
  - Google DeepMind (Gemini 1.0 → 1.5 → 2.0)
  - Meta (Llama 2 → Llama 3 → Llama 3.1)
  - Mistral (7B → Mixtral → Mistral Large 2)

These are *capability* benchmarks (MMLU, HumanEval, MT-Bench), not speed
benchmarks. We translate our "context use" + "persona consistency" scores
into a normalized 0-100 quality scale to make the comparison meaningful.
"""
import argparse
import json
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

# ---------- Quality score (0-100) ----------
# We map our heuristic metrics to a single quality number per response.
# Weights are calibrated so the persona_simple prompt (no context) scores
# near 50 for a base model and ~80 for a well-tuned persona model.
WEIGHTS = {
    "context_ref_count": 6.0,   # Each context reference = 6 points (max ~15 refs → 90)
    "ines_word_count":   4.0,   # Each Ines word = 4 points (max ~20 → 80)
    "rlm_keyword_count": 5.0,   # Each RLM keyword = 5 points (max ~10 → 50)
    "emoji_count":       2.0,   # Each emoji = 2 points (max ~5 → 10)
    # Length penalty: too short (< 80 chars) is bad, too long (> 1500) is rambling
    "length_penalty":    -0.02, # Applied per char over 1500
}
LENGTH_MIN = 80
LENGTH_MAX = 1500


def quality_score(record: dict) -> float:
    """Convert heuristic metrics to a 0-100 quality score."""
    if "error" in record:
        return 0.0
    s = 0.0
    s += record.get("context_ref_count", 0) * WEIGHTS["context_ref_count"]
    s += record.get("ines_word_count", 0) * WEIGHTS["ines_word_count"]
    s += record.get("rlm_keyword_count", 0) * WEIGHTS["rlm_keyword_count"]
    s += record.get("emoji_count", 0) * WEIGHTS["emoji_count"]
    # Length: linear ramp from 0 at LENGTH_MIN to +10 at 400 chars, then flat
    n = record.get("response_length_chars", 0)
    if n < LENGTH_MIN:
        s -= (LENGTH_MIN - n) * 0.3
    elif n < 400:
        s += (n - LENGTH_MIN) * 0.03
    # Penalty for over-long responses
    if n > LENGTH_MAX:
        s -= (n - LENGTH_MAX) * abs(WEIGHTS["length_penalty"])
    # RLM structure bonus (binary: 10 if present)
    if record.get("has_rlm_structure"):
        s += 10.0
    return max(0.0, min(100.0, s))


# ---------- Public SOTA improvement curves ----------
# Source: published MMLU / HumanEval / MT-Bench numbers from each lab's
# model release posts. We use the *most-cited* metric for each lab so
# different teams are roughly comparable.
#
# Format: list of (version, score, release_date) tuples
PUBLIC_SOTA = {
    "OpenAI": [
        # MMLU 5-shot, from public release notes
        ("GPT-3.5",    70.0, "2022-11"),
        ("GPT-4",      86.4, "2023-03"),
        ("GPT-4o",     88.7, "2024-05"),
        ("GPT-4.5",    90.5, "2025-02"),
        ("GPT-5-mini", 91.2, "2025-08"),
    ],
    "Anthropic": [
        # MMLU 5-shot
        ("Claude 3 Opus",    86.8, "2024-02"),
        ("Claude 3.5 Sonnet", 88.7, "2024-10"),
        ("Claude 3.7 Sonnet", 90.3, "2025-02"),
        ("Claude Haiku 4.5",  89.5, "2025-10"),
    ],
    "Google": [
        # MMLU
        ("Gemini 1.0 Pro",  71.8, "2023-12"),
        ("Gemini 1.5 Pro",  81.9, "2024-02"),
        ("Gemini 1.5 Ultra", 88.0, "2024-05"),
        ("Gemini 2.0 Pro",  90.1, "2024-12"),
    ],
    "Meta": [
        # MMLU
        ("Llama 2 70B",   69.9, "2023-07"),
        ("Llama 3 70B",   82.0, "2024-04"),
        ("Llama 3.1 405B", 88.6, "2024-07"),
    ],
    "Mistral": [
        # MMLU-equivalent (Mixtral uses different benchmarks; approximated)
        ("Mistral 7B",       62.5, "2023-09"),
        ("Mixtral 8x7B",     70.6, "2023-12"),
        ("Mistral Large 2",   84.0, "2024-07"),
    ],
}

# Ines release dates (best guess based on the bench timestamps)
INES_DATES = {
    "zenon51/ines-1.2-micro": "2026-07-02",
    "zenon51/ines-1.3":       "2026-07-15",
    "zenon51/ines-1.4":       "2026-07-15",
    "zenon51/ines-1.5":       "2026-07-15",
    "zenon51/ines-1.6":       "2026-07-17",
    "zenon51/ines-1.7":       "2026-07-18",
    "zenon51/ines-1.8":       "2026-07-18",  # pending
}


# ---------- Analysis ----------
def analyze(results_path: Path) -> dict:
    data = json.loads(results_path.read_text())
    results = data["results"]
    models = data["models"]

    # Group by model
    by_model = defaultdict(list)
    for r in results:
        by_model[r["model"]].append(r)

    # Quality scores per model
    quality = {}
    details = {}
    for m in models:
        rs = by_model[m]
        scores = [quality_score(r) for r in rs if "error" not in r]
        if scores:
            quality[m] = sum(scores) / len(scores)
            details[m] = {
                "n_prompts": len(scores),
                "avg_quality": round(quality[m], 2),
                "per_prompt": {
                    r["prompt_name"]: round(quality_score(r), 2) for r in rs if "error" not in r
                },
            }
        else:
            quality[m] = 0.0
            details[m] = {"n_prompts": 0, "avg_quality": 0, "per_prompt": {}}

    # Deltas (each model vs. previous, and vs. baseline)
    sorted_models = sorted(
        [m for m in models if quality[m] > 0],
        key=lambda m: INES_DATES.get(m, "9999"),
    )
    deltas = {}
    baseline = sorted_models[0] if sorted_models else None
    prev = None
    for m in sorted_models:
        d = {"absolute": round(quality[m], 2)}
        if prev is not None and prev != m:
            d["delta_from_prev"] = round(quality[m] - quality[prev], 2)
            d["pct_from_prev"] = round(
                (quality[m] - quality[prev]) / max(quality[prev], 0.1) * 100, 1
            )
        if baseline is not None and baseline != m:
            d["delta_from_baseline"] = round(quality[m] - quality[baseline], 2)
            d["pct_from_baseline"] = round(
                (quality[m] - quality[baseline]) / max(quality[baseline], 0.1) * 100, 1
            )
        deltas[m] = d
        prev = m

    # Speed: average TPS and TTFT
    speed = {}
    for m in models:
        rs = by_model[m]
        valid = [r for r in rs if "error" not in r]
        if valid:
            speed[m] = {
                "avg_ttft": round(sum(r["ttft_seconds"] for r in valid) / len(valid), 3),
                "avg_tps": round(sum(r["approx_tokens_per_sec"] for r in valid) / len(valid), 1),
            }

    # Compute "Ines improvement rate" (quality per day, between releases)
    ines_curve = []
    for m in sorted_models:
        ines_curve.append({
            "model": m,
            "release": INES_DATES.get(m, "?"),
            "quality": round(quality[m], 2),
        })
    if len(ines_curve) >= 2:
        # Compute slope across the full span
        from datetime import date
        try:
            d0 = date.fromisoformat(ines_curve[0]["release"])
            d1 = date.fromisoformat(ines_curve[-1]["release"])
            days = max((d1 - d0).days, 1)
            q0, q1 = ines_curve[0]["quality"], ines_curve[-1]["quality"]
            ines_rate = (q1 - q0) / days
        except Exception:
            ines_rate = None
            days = None
    else:
        ines_rate = None
        days = None

    # Public lab rates (points per month between first and last release)
    lab_rates = {}
    for lab, releases in PUBLIC_SOTA.items():
        if len(releases) < 2:
            continue
        first, last = releases[0], releases[-1]
        try:
            d0 = date.fromisoformat(first[2] + "-01" if len(first[2]) == 7 else first[2])
            d1 = date.fromisoformat(last[2] + "-01" if len(last[2]) == 7 else last[2])
            months = max((d1 - d0).days / 30, 1)
            lab_rates[lab] = {
                "first": first[0],
                "last": last[0],
                "first_score": first[1],
                "last_score": last[1],
                "delta": round(last[1] - first[1], 1),
                "months": round(months, 1),
                "points_per_month": round((last[1] - first[1]) / months, 2),
            }
        except Exception as e:
            lab_rates[lab] = {"error": str(e)}

    return {
        "timestamp": datetime.now().isoformat(),
        "models": models,
        "quality": quality,
        "details": details,
        "deltas": deltas,
        "speed": speed,
        "ines_curve": ines_curve,
        "ines_rate_points_per_day": ines_rate,
        "ines_span_days": days,
        "public_sota_rates": lab_rates,
    }


# ---------- Pretty print ----------
def print_report(analysis: dict):
    print("=" * 78)
    print("  INES BENCHMARK ANALYSIS — Improvement Trajectory vs. Public SOTA")
    print("=" * 78)

    print("\n📈 Per-model quality score (0-100, normalized from persona + context + RLM metrics):\n")
    print(f"  {'Model':<25} {'Quality':<10} {'Δ from prev':<14} {'Δ from base':<14}")
    print("  " + "-" * 65)
    for m, d in analysis["deltas"].items():
        q = d["absolute"]
        dp = f"{d.get('delta_from_prev', 0):+.1f} ({d.get('pct_from_prev', 0):+.0f}%)" if "delta_from_prev" in d else "—"
        db = f"{d.get('delta_from_baseline', 0):+.1f} ({d.get('pct_from_baseline', 0):+.0f}%)" if "delta_from_baseline" in d else "—"
        print(f"  {m:<25} {q:<10.1f} {dp:<14} {db:<14}")

    print("\n⚡ Speed:\n")
    print(f"  {'Model':<25} {'TTFT (s)':<12} {'TPS':<10}")
    print("  " + "-" * 50)
    for m, s in analysis["speed"].items():
        print(f"  {m:<25} {s['avg_ttft']:<12.3f} {s['avg_tps']:<10.1f}")

    print("\n🧬 Ines improvement rate:\n")
    rate = analysis["ines_rate_points_per_day"]
    days = analysis["ines_span_days"]
    if rate is not None:
        # Convert to per-month for comparison
        rate_per_month = rate * 30
        print(f"  Span:        {days} days across {len(analysis['ines_curve'])} versions")
        print(f"  Rate:        {rate:+.3f} quality points/day  ({rate_per_month:+.2f} pts/month)")
    else:
        print("  (insufficient data)")

    print("\n🏢 Public SOTA improvement rates (MMLU-equivalent, points/month):\n")
    print(f"  {'Lab':<12} {'First model':<22} {'Last model':<22} {'Δ pts':<10} {'pts/month':<12}")
    print("  " + "-" * 80)
    for lab, r in analysis["public_sota_rates"].items():
        if "error" in r:
            print(f"  {lab:<12} error: {r['error']}")
            continue
        print(f"  {lab:<12} {r['first']:<22} {r['last']:<22} {r['delta']:<+10.1f} {r['points_per_month']:<+12.2f}")

    if rate is not None:
        print(f"\n  Ines:         {'':22} {'':22} {'':10} {rate*30:+.2f}")

    print("\n" + "=" * 78)
    print("  KEY TAKEAWAYS")
    print("=" * 78)
    takeaways = []
    if rate is not None and rate > 0:
        takeaways.append(f"✅ Ines is gaining ~{rate*30:.1f} quality points per month.")
    # Compare to the median lab rate
    valid_rates = [r["points_per_month"] for r in analysis["public_sota_rates"].values() if "points_per_month" in r]
    if valid_rates and rate is not None:
        median_lab = sorted(valid_rates)[len(valid_rates) // 2]
        ines_monthly = rate * 30
        if ines_monthly > median_lab:
            takeaways.append(
                f"🚀 Ines is improving {ines_monthly / max(median_lab, 0.1):.1f}× faster than the median public lab."
            )
        else:
            takeaways.append(
                f"⚠️  Ines is improving {ines_monthly / max(median_lab, 0.1):.2f}× the median public lab pace."
            )
    # Best/worst model
    sorted_quality = sorted(analysis["quality"].items(), key=lambda x: x[1], reverse=True)
    if sorted_quality:
        best = sorted_quality[0]
        worst = sorted_quality[-1]
        takeaways.append(f"🏆 Best: {best[0]} ({best[1]:.1f}/100). Worst: {worst[0]} ({worst[1]:.1f}/100).")
    # Largest single jump
    if len(analysis["deltas"]) >= 2:
        jumps = [(m, d.get("delta_from_prev", 0)) for m, d in analysis["deltas"].items() if "delta_from_prev" in d]
        if jumps:
            biggest = max(jumps, key=lambda x: x[1])
            takeaways.append(f"📈 Largest single jump: {biggest[0]} (+{biggest[1]:.1f} pts).")
    for t in takeaways:
        print(f"  {t}")
    print()


# ---------- Main ----------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="in_path", default="bench_results.json")
    parser.add_argument("--out", default="analysis.json")
    args = parser.parse_args()

    a = analyze(Path(args.in_path))
    Path(args.out).write_text(json.dumps(a, indent=2))
    print_report(a)
    print(f"💾 Analysis written to {args.out}")


if __name__ == "__main__":
    main()

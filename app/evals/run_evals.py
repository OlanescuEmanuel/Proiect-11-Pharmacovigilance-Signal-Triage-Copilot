"""
Runs the test set (cases.json) through the mock AI and the real model and saves the results.

For every case: the input (report counts of one drug-event pair) goes through signal_stats and
then through mock_model.predict and real_model.predict - the same calls the app makes.
Two checks per case:
- priority: the predicted priority is one of the expected priorities (High / Medium / Low);
- real signal: the model calls the pair a signal (High or Medium) exactly when it is a real
  adverse reaction (the question the MIRPR model was trained on).

Outputs: results.md (readable table) and results.json.
Run from the app folder:  python evals/run_evals.py
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import mock_model  # noqa: E402
import real_model  # noqa: E402
import signal_stats  # noqa: E402

MODELS = {"mock": mock_model, "model": real_model}


def run():
    spec = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))
    rows = []
    for case in spec["cases"]:
        end_month = case.get("data_until", spec["data_until"])   # app cases: the month of the app's data
        signal = case["input"]
        stats = signal_stats.compute_all(signal)
        row = {"id": case["id"], "source": case["source"], "expected": case["expected"], "why": case["why"]}
        for name, module in MODELS.items():
            kwargs = {"end_month": end_month} if module is real_model else {}
            prediction = module.predict(signal, stats, **kwargs)
            row[name] = {"priority": prediction["label"], "score": prediction["score"],
                         "pass": prediction["label"] in case["expected"]["priority"],
                         "signal_ok": (prediction["label"] != "Low") == case["expected"]["is_real_signal"],
                         "top_factor": prediction["factors"][0][0] if prediction["factors"] else "-"}
        rows.append(row)
    return spec, rows


def to_markdown(spec, rows):
    lines = [
        "# Evaluation results — mock vs real model",
        "",
        f"Test set: `cases.json` ({len(rows)} cases, status: {spec['status']}). "
        "**Priority** passes when the predicted priority is one of the expected ones. "
        "**Real signal** passes when the prediction calls the pair a signal (High or Medium) exactly when it is "
        "a real adverse reaction (✔ / ✘).",
        "",
        "| Case | Expected priority | Real signal? | Mock | Model | Model's main reason |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        def cell(name):
            m = r[name]
            return (f"{'✅' if m['pass'] else '❌'} {m['priority']} ({m['score']:.2f}) "
                    f"{'✔' if m['signal_ok'] else '✘'}")
        lines.append(f"| {r['id'].replace('__', ' → ')} | {' / '.join(r['expected']['priority'])} | "
                     f"{'yes' if r['expected']['is_real_signal'] else 'no'} | {cell('mock')} | {cell('model')} | "
                     f"{r['model']['top_factor']} |")
    for name in MODELS:
        passed = sum(r[name]["pass"] for r in rows)
        signal_ok = sum(r[name]["signal_ok"] for r in rows)
        lines.append("")
        lines.append(f"**{name}: priority {passed} / {len(rows)} · real signal {signal_ok} / {len(rows)}.**")
    lines += ["", "## Why each case expects this", ""]
    lines += [f"- **{r['id'].replace('__', ' → ')}** — {r['why']}" for r in rows]
    return "\n".join(lines) + "\n"


def main():
    spec, rows = run()
    (HERE / "results.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    (HERE / "results.md").write_text(to_markdown(spec, rows), encoding="utf-8")
    for name in MODELS:
        print(f"{name}: priority {sum(r[name]['pass'] for r in rows)} / {len(rows)} · "
              f"real signal {sum(r[name]['signal_ok'] for r in rows)} / {len(rows)}")
    print(f"Saved {HERE / 'results.md'}")


if __name__ == "__main__":
    main()

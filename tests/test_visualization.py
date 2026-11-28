
import json
import subprocess
import sys
from pathlib import Path


def test_visualization_pipeline(tmp_path):

    results = {}

    for name in [
        "icd_baseline",
        "single_llm",
        "multi_agent",
        "adaptive_agent"
    ]:

        results[name] = {
            "n_patients": 10,
            "metrics": {
                "accuracy": 0.8,
                "f1": 0.8,
                "auroc": 0.85,
                "sensitivity": 0.8,
                "specificity": 0.8,
                "ppv": 0.8
            },
            "confusion_matrix": {
                "matrix": [[4, 1], [1, 4]]
            },
            "costs": {
                "latency_seconds_mean": 0.5,
                "latency_seconds_total": 5,
                "input_tokens": 100,
                "output_tokens": 20,
                "llm_calls": 10
            },
            "routes": {
                "single": 8,
                "escalated": 2
            }
        }

    results_file = tmp_path / "results.json"
    output_dir = tmp_path / "figures"

    results_file.write_text(
        json.dumps({"results": results})
    )

    script = (
        Path(__file__).resolve().parents[1]
        / "visualize_results.py"
    )

    subprocess.run(
        [
            sys.executable,
            str(script),
            "--results", str(results_file),
            "--output", str(output_dir)
        ],
        check=True
    )

    expected = {
        "model_performance.png",
        "classification_performance.png",
        "confusion_icd_baseline.png",
        "confusion_single_llm.png",
        "confusion_multi_agent.png",
        "confusion_adaptive_agent.png",
        "runtime.png",
        "token_usage.png",
        "llm_calls.png",
        "adaptive_routes.png"
    }

    actual = {
        path.name
        for path in output_dir.glob("*.png")
    }

    assert actual == expected

    for filename in expected:
        assert (output_dir / filename).stat().st_size > 0

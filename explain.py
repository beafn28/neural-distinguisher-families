import argparse
import csv
import json
from pathlib import Path
import urllib.error
import urllib.request

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="a completed results directory")
    parser.add_argument("--model", default="qwen2.5-coder:7b")
    parser.add_argument("--url", default="http://127.0.0.1:11434")
    args = parser.parse_args()

    metadata = json.loads((args.results / "metadata.json").read_text())
    if metadata.get("status") != "complete":
        parser.error("run is incomplete; finish the experiment first")
    with (args.results / "metrics.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    by_id = {f"{r['cipher']}/r{r['rounds']}/{r['method']}": r for r in rows}

    schema = {
        "type": "object",
        "properties": {
            "observations": {"type": "array", "minItems": 1, "maxItems": 4,
                "items": {"type": "object", "properties": {
                    "row_id": {"type": "string", "enum": list(by_id)},
                    "text": {"type": "string"}},
                    "required": ["row_id", "text"], "additionalProperties": False}},
            "limitations": {"type": "array", "minItems": 1, "maxItems": 4,
                            "items": {"type": "string"}}},
        "required": ["observations", "limitations"], "additionalProperties": False}

    context = (
        "Summarize this synthetic round-reduced block-cipher distinguisher "
        "experiment in English. Ciphers may include Speck32/64 (ARX), "
        "Simon32/64 (AND-RX) and PRESENT-80 (SPN). Positive pairs share a fixed "
        "plaintext XOR difference; negative pairs use independent uniform "
        "plaintexts under the same per-pair key. Splits are key-disjoint and "
        "class-balanced. The bit baseline uses independent XOR-bit likelihoods; "
        "the MLP uses the features recorded in each row. Use only supplied "
        "measurements and cite a row_id for every observation. A Wilson interval "
        "concerns sampling uncertainty for a fixed trained model, not variation "
        "across runs. Accuracy near 0.5 does not prove security. Distinguishing "
        "is not key recovery, decryption, malware detection or an AV/EDR "
        "evaluation. Block sizes differ (32 vs 64 bits), so compare per design, "
        "not as one leaderboard. If shuffled_labels is True, labels were "
        "independently shuffled in all splits AFTER encryption. Return JSON "
        "matching the schema."
    )
    body = dict(model=args.model, stream=False, keep_alive=0, format=schema,
                options=dict(temperature=0, seed=42, num_ctx=8192, num_predict=1500),
                messages=[dict(role="system", content=context),
                          dict(role="user", content=json.dumps(by_id))])
    (args.results / "llm-request.json").write_text(json.dumps(body, indent=2) + "\n")

    request = urllib.request.Request(args.url.rstrip("/") + "/api/chat",
                                     data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            result = json.load(response)
        (args.results / "llm-response.json").write_text(json.dumps(result, indent=2) + "\n")
        if not result.get("done") or result.get("done_reason") == "length":
            raise ValueError("model response is incomplete")
        report = json.loads(result["message"]["content"])
        if not isinstance(report.get("observations"), list) or not report["observations"]:
            raise ValueError("missing observations")
        for item in report["observations"]:
            if item.get("row_id") not in by_id or not isinstance(item.get("text"), str):
                raise ValueError("invalid observation or unknown evidence row")
        if not isinstance(report.get("limitations"), list) or not report["limitations"]:
            raise ValueError("missing limitations")
        if not all(isinstance(s, str) for s in report["limitations"]):
            raise ValueError("invalid limitations")
    except (urllib.error.URLError, TimeoutError, ValueError, KeyError, TypeError) as error:
        raise SystemExit(f"[=^..^=] LLM report failed: {error}") from error

    (args.results / "llm-report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()

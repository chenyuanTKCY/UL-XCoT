# Running experiments

Run the scripts from the repository root. Generate the PolyMath routing table with `bash scripts/get_assislan.sh` before running any PolyMath inference script.

| Script | Task |
| --- | --- |
| `infer.sh` | UL-XCoT on PolyMath |
| `CLSP_acc.sh` | CLSP on PolyMath |
| `self_consistency.sh` | Self-consistency on PolyMath |
| `infer_MMLU.sh` | CLSP token cost on MMLU-ProX-Lite |
| `get_cost.sh` | Token counts and latency for UL-XCoT |
| `get_acc.sh` | Answer accuracy with an LLM judge, using `OPENAI_API_KEY` |

Use the same `QUERY_DIFF` for inference and evaluation.

```bash
bash scripts/infer.sh
bash scripts/get_cost.sh
```

Set `OUTPUT_PATH` to use a separate results directory for each run. Use `DEVICE_ID` to select a GPU, `PYTHON_BIN` to select the interpreter, and `VLLM_SRC` to point to another checkout of the vLLM fork. Each script forwards additional arguments to its Python entry point.

Optional AutoCAP runs read the auxiliary language set from `ULXCOT_AUXILIARY_SET` and the voting scores from `ULXCOT_AUXILIARY_SCORES`. Both variables take JSON file paths.

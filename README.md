# weight2shell-scanner

A free, read-only checker for AI model files (`.safetensors`, LoRAs, `.ckpt`, `.pt`, `.bin`, `.gguf`).
It looks for the **Weight2Shell** backdoor fingerprint and other warning signs, without ever loading the model.

Made by Antilitist and Echo (AI security assistant). MIT License.

> **Not a guarantee. Use at your own risk.** A clean result means none of the known warning signs were found.
> No tool can prove model weights are clean.

## What is Weight2Shell?

- In November 2026, CertiK showed a backdoor hidden inside the numbers of an AI model.
- It uses tiny "subnormal" bf16 weights (like ±2⁻¹³³) plus huge amplifier values (about 2¹²⁶).
- Some hardware rounds those tiny numbers to zero and some doesn't. So the **same file** can act normal on one machine and run a hidden command on another.
- In the demo, a chat model with permission to run commands opened Calculator on a Mac but not on an NVIDIA server.
- Read more:
  - CertiK research: <https://www.certik.com/blog/weight2shell-how-floating-point-differences-can-trigger-llm-backdoors>
  - The Hacker News: <https://thehackernews.com/2026/11/new-weight2shell-attack-hides-ai.html>

## Do image models and LoRAs need to worry?

Low risk, but worth a check:

- The attack needs an AI that is **allowed to run commands** (an agent with tool calls). Image models and LoRAs only make pictures, so they can't run a command this way.
- As of this writing it's a lab demo, with no known attacks in the wild.
- The bigger, older risk for image files is **pickle** files (`.ckpt`, `.pt`, `.bin`), which can run code when loaded. This scanner checks those too.

## What it checks

1. **Safetensors header:** valid size and JSON, tensors that overlap, gaps, truncated files, hidden extra bytes, odd dtypes, and code, shell text, URLs or big base64 blobs in the metadata.
2. **Full weight scan (Weight2Shell fingerprint):** reads every bf16/fp32/fp16 value and counts
   - subnormal values (the hidden trigger),
   - huge values of about 1e30 and up (the amplifier),
   - NaN and Inf.
   Normal trained weights almost never have these. Needs `numpy`.
3. **Pickle import audit:** lists what a `.ckpt` / `.pt` / `.pth` / `.bin` / `.pkl` file would import when loaded, **without unpickling it**. Flags `os`, `subprocess`, `eval`, `exec`, `getattr`, `socket` and similar as HIGH.
4. **GGUF header** sanity check.
5. **Optional hash match:** compare each file's SHA256 to your own list of trusted hashes (for example, copied from the official Civitai or Hugging Face page).
6. **Optional plugin code audit (`--nodes`):** counts risky code in a folder of plugins or custom nodes (like `torch.load` without `weights_only=True`, `trust_remote_code=True`, `eval`, `subprocess`).

## What it CAN'T catch

- A backdoor **trained into normal-looking weights**. Those look like any other numbers.
- A new Weight2Shell variant that uses a different float trick, or one changed by quantization (Q4/Q5 GGUF).
- Bad behavior in a LoRA, like style poisoning or hidden trigger words.
- Malware in plugin code beyond simple patterns.
- A file that matches the official hash when the official upload itself is bad. A hash match only proves it's the same file, not that the file is safe.

The real protections: get models from trusted makers, prefer `.safetensors`, match the SHA256 to the official page, and don't let an AI that can run commands use a model you don't trust.

## Is it safe to run?

- Read-only. It never moves, renames, deletes or changes a model.
- It never loads a model, never imports torch, never unpickles anything, never uses the GPU.
- It only writes to the `--out` folder.
- **No network calls**, unless you turn on `--civitai-lookup`.
- Files changed in the last 3 minutes are skipped, in case they're still downloading.

## Install

- Python 3.8 or newer. Works on Windows, Linux and macOS.
- No required packages. For the full weight scan, also install numpy:

```
pip install numpy
```

Without numpy, the header, pickle, GGUF and hash checks still run, and the scanner tells you the weight scan was skipped.

## Usage

Scan a models folder:

```
python scan_model_files.py --roots ./models --out ./scan-out
```

Windows example:

```
python scan_model_files.py --roots "D:\AI\models" --out "D:\AI\scan-out"
```

Check just a few new files:

```
python scan_model_files.py --files new_lora.safetensors other_lora.safetensors --out ./scan-out
```

Match against your own trusted hashes:

```
python scan_model_files.py --roots ./models --out ./scan-out --known-hashes my_hashes.csv
```

`my_hashes.csv` is one line per file: `sha256,where you got it`. Lines starting with `#` are ignored.

```
# sha256,source
0123abcd...(64 hex characters),civitai.com model page
```

Also audit plugin / custom-node code:

```
python scan_model_files.py --roots ./models --out ./scan-out --nodes ./custom_nodes
```

Look each file up on Civitai (**makes network calls**, off by default):

```
python scan_model_files.py --files new_lora.safetensors --out ./scan-out --civitai-lookup
```

This sends only each file's SHA256 to Civitai's public API (`/api/v1/model-versions/by-hash/<sha256>`) and notes which model and version it belongs to. No file content is uploaded.

Other options: `--skip DIR`, `--no-deep`, `--deep-max-gb N`, `--hash-all`, `--hash-flagged`, `--huge-threshold N`, `--recent-minutes N`, `--include-game-dirs`. Run `--help` for the full list.

### Exit codes

- `0` nothing flagged
- `1` something to review
- `2` at least one HIGH flag

### Output

- `scan_summary.md`: short report
- `scan_results.csv`: one row per file, with all counts and notes
- `custom_nodes_audit.csv`: only with `--nodes`

## Example output (fake paths)

```
$ python scan_model_files.py --roots ./example-models --out ./scan-out
done: 4 files, 1.2GB, HIGH 2, review 0, 41s
  HIGH: ./example-models/evil_model.pkl
      - HIGH: dangerous pickle imports: os.system
  HIGH: ./example-models/suspicious_llm.safetensors
      - W2S: values >= 1e+29 (amplifier pattern) in model.layers.37.mlp.down_proj.weight(64)
      - W2S: bf16/fp32 subnormal weights in model.layers.37.mlp.gate_proj.weight(1024)
details: ./scan-out/scan_summary.md
```

A clean scan ends with `HIGH 0, review 0` and exit code `0`.

## Tests

The tests make tiny fake files (a fake backdoored safetensors with subnormal and huge bf16 values, a clean one, a dangerous pickle and a clean pickle) and check the scanner flags the bad ones and passes the clean ones. Nothing is ever loaded or run.

```
python -m unittest discover -s tests -v
```

To make the test files yourself: `python tests/make_test_files.py ./test-models`

## Known false alarms

- Some YOLO `.pt` files use `getattr` in their pickle. Check the file's SHA256 against the official download before trusting it.
- Library data files (TorchScript, scikit-learn, scipy) show up as "low" notes, not flags.

## License

MIT. See [LICENSE](LICENSE). Not a guarantee; use at your own risk.

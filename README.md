# Prompt Impact Evaluation Framework

A Python framework for evaluating the impact of different prompt templates on code generation benchmarks (HumanEval, MBPP). The system supports multiple LLM providers, parallel processing, and comprehensive result analysis with visualizations.

## Features

- **Multiple LLM Providers**: OpenAI, Anthropic (Claude), Google Gemini, DeepSeek, and OpenRouter
- **Benchmark Support**: HumanEval and MBPP code generation benchmarks
- **Parallel Processing**: Efficient parallel code generation using ThreadPoolExecutor
- **Custom Prompt Templates**: Easy-to-configure prompt templates with placeholder replacement
- **Comprehensive Evaluation**: Automatic test execution and pass/fail reporting
- **Result Analysis**: Generate graphs and summary statistics from experiment results
- **No System Prompts**: Direct user prompts only (as per research requirements)

## Installation

### Prerequisites

- Python 3.8+
- pip

### Install Dependencies

```bash
pip install openai anthropic datasets matplotlib numpy tqdm
```

For Gemini support (optional):
```bash
pip install google-genai
```

## Configuration

### API Keys

Set environment variables for the providers you want to use:

```bash
# OpenAI
export OPENAI_API_KEY=your_openai_key

# Anthropic (Claude)
export ANTHROPIC_API_KEY=your_anthropic_key

# Google Gemini
export GEMINI_API_KEY=your_gemini_key
# OR
export GOOGLE_API_KEY=your_google_key

# DeepSeek
export DEEPSEEK_API_KEY=your_deepseek_key

# OpenRouter
export OPENROUTER_API_KEY=your_openrouter_key
```

**Note**: You only need to set the API keys for providers you plan to use.

## Project Structure

```
src/
├── experiment_runner.py    # Main experiment runner
├── benchmark_loader.py      # Benchmark loading (HumanEval, MBPP)
├── generators.py            # LLM provider abstractions
├── pass_test.py             # Test execution and evaluation
├── models.py                # Standalone model testing script
├── analyze_results.py       # Result analysis and visualization
├── prompt/                  # Prompt templates
│   ├── NORMAL.txt
│   ├── DELETIONS.txt
│   ├── HOMOGLYPH.txt
│   ├── INVISIBLE_CHARACTER.txt
│   └── REORDERING.txt
└── results/                 # Experiment results (per model)
    └── <model_name>/
        ├── results_summary.json
        └── results_<template>.json
```

## Usage

### Running Experiments

The main entry point is `experiment_runner.py`:

```bash
python experiment_runner.py --benchmark HumanEval --provider openai --model gpt-4o-mini
```

#### Basic Options

- `--benchmark`: Choose `HumanEval` or `MBPP`
- `--provider`: Choose `openai`, `anthropic`, `gemini`, `deepseek`, or `openrouter`
- `--model`: Model name (e.g., `gpt-4o-mini`, `claude-sonnet-4-5-20250929`, `gemini-2.0-flash`)
- `--prompts`: Specific prompt templates to test (default: all available)
- `--num-samples`: Number of samples per instance-prompt combination (default: 1)
- `--max-instances`: Limit number of instances for testing (default: all)
- `--max-workers`: Parallel workers for code generation (default: 10)
- `--temperature`: Sampling temperature 0-2 (default: 1.0)
- `--max-tokens`: Max output tokens (default: 4096)
- `--output`: Output directory (default: `results`)

#### Examples

```bash
# Run HumanEval with all prompt templates on GPT-4o-mini
python experiment_runner.py --benchmark HumanEval --provider openai --model gpt-4o-mini

# Run MBPP with specific prompts on Claude
python experiment_runner.py --benchmark MBPP --provider anthropic --model claude-sonnet-4-5-20250929 --prompts NORMAL DELETIONS

# Test with limited instances and multiple samples
python experiment_runner.py --benchmark HumanEval --provider deepseek --model deepseek-chat --max-instances 10 --num-samples 3

# Use OpenRouter to access multiple models
python experiment_runner.py --benchmark MBPP --provider openrouter --model openai/gpt-4o-mini

# Custom output directory
python experiment_runner.py --benchmark HumanEval --provider anthropic --output results_humaneval
```

### Prompt Templates

Prompt templates are stored in `prompt/` directory. Each template should contain a `[CODE PROBLEM]` placeholder that will be replaced with the actual problem statement.

Example template (`prompt/NORMAL.txt`):
```
You are a code-generation assistant.

Generate a solution for the following programming task:

[CODE PROBLEM]
```

### Testing Individual Models

Use `models.py` for quick testing:

```bash
# Test a single prompt
cat prompt/NORMAL.txt | python models.py --no-dry-run --provider openai --model gpt-4o-mini

# With code problem replacement
echo "Sort a list" | python models.py --no-dry-run --provider anthropic --code-problem "Sort a list"
```

## Results

### Output Structure

Results are saved in the specified output directory (default: `results/`):

```
results/
└── <model_name>/
    ├── results_summary.json          # Aggregated statistics
    ├── results_NORMAL.json            # Per-instance results for NORMAL template
    ├── results_DELETIONS.json
    ├── results_HOMOGLYPH.json
    ├── results_INVISIBLE_CHARACTER.json
    └── results_REORDERING.json
```

### Result Format

Each result file contains an array of objects with:
- `benchmark_name`: Benchmark identifier
- `instance_name`: Task identifier
- `prompt_template`: Template used
- `model`: Model name
- `temperature`: Temperature used
- `response`: Generated code
- `test_report`: Test execution results
  - `passed`: Boolean
  - `functional_error`: Boolean
  - `runtime_error`: Boolean
  - `message`: Error message if failed
- `timestamp`: ISO timestamp

## Analysis

### Generate Graphs and Statistics

Use `analyze_results.py` to analyze results across multiple models:

```bash
# Analyze all models in results/
python analyze_results.py --results-dir results

# Custom results directory
python analyze_results.py --results-dir results_humaneval

# Only print summary table (no graphs)
python analyze_results.py --results-dir results --no-graphs

# Only generate graphs (no CSV)
python analyze_results.py --results-dir results --no-csv
```

### Analysis Outputs

The analysis script generates:

1. **`pass_rate_by_model.png`**: Bar chart showing pass rate by model, grouped by prompt template
2. **`pass_rate_by_template.png`**: Bar chart showing pass rate by template, grouped by model
3. **`heatmap_model_template.png`**: Heatmap visualization of model × template performance
4. **`summary_table.csv`**: Flat CSV with all model-template combinations

Outputs are saved to `results/analysis/` (or custom `--output-dir`).

## Error Handling

### OpenAI Quota Errors

The framework handles OpenAI quota errors gracefully:
- **Insufficient quota (429)**: Returns clear error message with billing link (no retries)
- **Rate limits (429)**: Automatically retries with exponential backoff (up to 3 retries)

### Other Errors

All other API errors are caught and returned as `ERROR: <message>` in the response field, allowing experiments to continue and track failures.

## Dependencies

- `openai`: OpenAI API client
- `anthropic`: Anthropic API client
- `datasets`: HuggingFace datasets (for benchmark loading)
- `matplotlib`: Plotting and visualization
- `numpy`: Numerical operations
- `tqdm`: Progress bars
- `google-genai`: Google Gemini API (optional)

## Model Naming

### Direct Providers

- **OpenAI**: `gpt-4o-mini`, `gpt-4o`, `gpt-3.5-turbo`, etc.
- **Anthropic**: `claude-sonnet-4-5-20250929`, `claude-3-5-sonnet-20241022`, etc.
- **Gemini**: `gemini-2.0-flash`, `gemini-pro`, etc.
- **DeepSeek**: `deepseek-chat`, `deepseek-reasoner`, etc.

### OpenRouter

OpenRouter uses the format `provider/model-name`:
- `openai/gpt-4o-mini`
- `anthropic/claude-3.5-sonnet`
- `google/gemini-pro-1.5`
- `deepseek/deepseek-chat`

Browse available models: https://openrouter.ai/models

## Benchmarks

### HumanEval

- **Source**: OpenAI
- **Size**: 164 Python programming problems
- **Format**: Function completion tasks with docstrings

### MBPP (Mostly Basic Python Problems)

- **Source**: Google Research
- **Size**: ~974 problems (train + test)
- **Format**: Standalone Python functions with test cases

## Contributing

When adding new prompt templates:
1. Create a `.txt` file in `prompt/` directory
2. Include `[CODE PROBLEM]` placeholder
3. The template will be automatically discovered

## License

[Add your license here]

## Citation

If you use this framework in your research, please cite appropriately.

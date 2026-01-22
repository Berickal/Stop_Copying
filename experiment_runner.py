#!/usr/bin/env python
"""
Main experiment runner for evaluating the impact of different prompts on benchmarks.
This script loads benchmarks, applies different prompt templates, generates code using
parallel processing, and evaluates the results.
"""

import argparse
import json
import os
from pathlib import Path
from typing import List, Dict, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, asdict
from datetime import datetime
from tqdm import tqdm

from benchmark_loader import Benchmark, MBPP, HumanEval, Instance
from pass_test import TestReport, evaluate_mbbp_instance, evaluate_human_eval_instance
from generators import create_generator


@dataclass
class ExperimentResult:
    """Stores the result of a single experiment."""
    benchmark_name: str
    instance_name: str
    prompt_template: str
    model: str
    temperature: float
    response: str
    test_report: TestReport
    timestamp: str


class PromptGenerator:
    """Handles loading and formatting prompt templates."""
    
    def __init__(self, prompt_dir: str = "prompt"):
        self.prompt_dir = Path(prompt_dir)
        self.templates = {}
        self._load_templates()
    
    def _load_templates(self):
        """Load all prompt templates from the prompt directory."""
        if not self.prompt_dir.exists():
            raise FileNotFoundError(f"Prompt directory not found: {self.prompt_dir}")
        
        for prompt_file in self.prompt_dir.glob("*.txt"):
            template_name = prompt_file.stem
            with open(prompt_file, 'r', encoding='utf-8') as f:
                self.templates[template_name] = f.read()
    
    def format_prompt(self, template_name: str, code_problem: str) -> str:
        """Format a prompt template by replacing [CODE PROBLEM] with the actual problem."""
        if template_name not in self.templates:
            raise ValueError(f"Template '{template_name}' not found. Available: {list(self.templates.keys())}")
        
        template = self.templates[template_name]
        if "[CODE PROBLEM]" not in template:
            raise ValueError(f"Template '{template_name}' does not contain [CODE PROBLEM] placeholder")
        
        return template.replace("[CODE PROBLEM]", code_problem)
    
    def list_templates(self) -> List[str]:
        """Return list of available prompt templates."""
        return list(self.templates.keys())


class CodeGenerator:
    """Handles parallel code generation using OpenAI or Anthropic API."""

    def __init__(
        self,
        provider: str,
        model: str,
        temperature: float = 1.0,
        max_workers: int = 10,
        max_tokens: int = 4096,
    ):
        self.backend = create_generator(
            provider=provider,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        self.provider = provider
        self.model = model
        self.temperature = temperature
        self.max_workers = max_workers

    def generate_code(self, prompt: str) -> str:
        """Generate code for a single prompt."""
        return self.backend.generate_code(prompt)
    
    def generate_code_batch(self, prompts: List[str]) -> List[str]:
        """Generate code for multiple prompts in parallel."""
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_prompt = {
                executor.submit(self.generate_code, prompt): i 
                for i, prompt in enumerate(prompts)
            }
            
            results = [None] * len(prompts)
            with tqdm(total=len(prompts), desc="Generating code", unit="prompt") as pbar:
                for future in as_completed(future_to_prompt):
                    idx = future_to_prompt[future]
                    try:
                        results[idx] = future.result()
                    except Exception as e:
                        results[idx] = f"ERROR: {str(e)}"
                    pbar.update(1)
            
            return results


class ExperimentRunner:
    """Main experiment runner that orchestrates the evaluation process."""
    
    def __init__(
        self,
        benchmark: Benchmark,
        prompt_generator: PromptGenerator,
        code_generator: CodeGenerator,
        num_samples: int = 1
    ):
        self.benchmark = benchmark
        self.prompt_generator = prompt_generator
        self.code_generator = code_generator
        self.num_samples = num_samples
        self.results: List[ExperimentResult] = []
    
    def evaluate_instance(
        self,
        instance: Instance,
        prompt_template: str,
        response: str
    ) -> TestReport:
        """Evaluate a generated code response against test cases."""
        benchmark_name = self.benchmark.name
        
        if benchmark_name == "MBPP":
            tests = instance.metadata.get("tests", [])
            return evaluate_mbbp_instance(response, tests, ref_output=instance.ref_output)
        elif benchmark_name == "HumanEval":
            tests = instance.metadata.get("tests", "")
            return evaluate_human_eval_instance(response, tests, ref_output=instance.ref_output)
        else:
            return TestReport(
                passed=False,
                functional_error=True,
                runtime_error=False,
                message=f"Unknown benchmark: {benchmark_name}"
            )
    
    def run_experiment(
        self,
        prompt_templates: List[str],
        max_instances: int = None
    ) -> List[ExperimentResult]:
        """
        Run the full experiment across all instances and prompt templates.
        
        Args:
            prompt_templates: List of prompt template names to test
            max_instances: Maximum number of instances to process (None for all)
        """
        instances = self.benchmark.data
        if max_instances:
            instances = instances[:max_instances]
        
        # Prepare all tasks
        tasks = []
        for instance in instances:
            for template_name in prompt_templates:
                for sample_idx in range(self.num_samples):
                    prompt = self.prompt_generator.format_prompt(template_name, instance.input)
                    tasks.append({
                        'instance': instance,
                        'template_name': template_name,
                        'prompt': prompt,
                        'sample_idx': sample_idx
                    })
        
        print(f"Running {len(tasks)} generation tasks in parallel...")
        
        # Generate all code in parallel
        prompts = [task['prompt'] for task in tasks]
        responses = self.code_generator.generate_code_batch(prompts)
        
        # Evaluate results
        results = []
        with tqdm(total=len(tasks), desc="Evaluating responses", unit="response") as pbar:
            for task, response in zip(tasks, responses):
                instance = task['instance']
                template_name = task['template_name']
                
                test_report = self.evaluate_instance(instance, template_name, response)
                
                result = ExperimentResult(
                    benchmark_name=self.benchmark.name,
                    instance_name=instance.metadata.get("name", "unknown"),
                    prompt_template=template_name,
                    model=self.code_generator.model,
                    temperature=self.code_generator.temperature,
                    response=response,
                    test_report=test_report,
                    timestamp=datetime.now().isoformat()
                )
                results.append(result)
                pbar.update(1)
        
        self.results = results
        return results
    
    def save_results(self, output_path: str):
        """
        Save experiment results to separate JSON files, one per prompt template.
        
        Args:
            output_path: Output directory or file prefix. If it ends with .json, 
                        it's treated as a prefix. Otherwise, it's treated as a directory.
        """
        if not self.results:
            print("No results to save.")
            return
        
        # Determine if output_path is a directory or file prefix
        if output_path.endswith('.json'):
            # Remove .json extension to use as prefix
            output_prefix = output_path[:-5]
            output_dir = os.path.dirname(output_prefix) if os.path.dirname(output_prefix) else '.'
            output_prefix = os.path.basename(output_prefix)
        else:
            # Treat as directory
            output_dir = output_path
            output_prefix = "results"
        
        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)
        
        # Group results by prompt template
        results_by_template = {}
        for result in self.results:
            template = result.prompt_template
            if template not in results_by_template:
                results_by_template[template] = []
            
            result_dict = {
                'benchmark_name': result.benchmark_name,
                'instance_name': result.instance_name,
                'prompt_template': result.prompt_template,
                'model': result.model,
                'temperature': result.temperature,
                'response': result.response,
                'test_report': {
                    'passed': result.test_report.passed,
                    'functional_error': result.test_report.functional_error,
                    'runtime_error': result.test_report.runtime_error,
                    'message': result.test_report.message
                },
                'timestamp': result.timestamp
            }
            results_by_template[template].append(result_dict)
        
        # Save each template's results to a separate file
        saved_files = []
        for template, template_results in results_by_template.items():
            # Sanitize template name for filename
            safe_template_name = "".join(c for c in template if c.isalnum() or c in ('-', '_')).strip()
            filename = f"{output_prefix}_{safe_template_name}.json"
            filepath = os.path.join(output_dir, filename)
            
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(template_results, f, indent=2, ensure_ascii=False)
            
            saved_files.append(filepath)
            print(f"Saved {len(template_results)} results for '{template}' to {filepath}")
        
        # Save summary file with overall statistics
        summary = {
            'benchmark_name': self.benchmark.name,
            'provider': self.code_generator.provider,
            'model': self.code_generator.model,
            'temperature': self.code_generator.temperature,
            'total_results': len(self.results),
            'templates': {}
        }
        
        for template, template_results in results_by_template.items():
            passed = sum(1 for r in template_results if r['test_report']['passed'])
            failed = len(template_results) - passed
            summary['templates'][template] = {
                'total': len(template_results),
                'passed': passed,
                'failed': failed,
                'pass_rate': (passed / len(template_results) * 100) if template_results else 0
            }
        
        summary_filename = f"{output_prefix}_summary.json"
        summary_filepath = os.path.join(output_dir, summary_filename)
        with open(summary_filepath, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        
        saved_files.append(summary_filepath)
        print(f"Saved summary to {summary_filepath}")
        print(f"\nTotal files saved: {len(saved_files)}")
    
    def print_summary(self):
        """Print a summary of experiment results."""
        if not self.results:
            print("No results to summarize.")
            return
        
        print("\n" + "="*80)
        print("EXPERIMENT SUMMARY")
        print("="*80)
        
        # Group by prompt template
        by_template = {}
        for result in self.results:
            template = result.prompt_template
            if template not in by_template:
                by_template[template] = {'total': 0, 'passed': 0, 'failed': 0}
            by_template[template]['total'] += 1
            if result.test_report.passed:
                by_template[template]['passed'] += 1
            else:
                by_template[template]['failed'] += 1
        
        for template, stats in by_template.items():
            pass_rate = (stats['passed'] / stats['total'] * 100) if stats['total'] > 0 else 0
            print(f"\n{template}:")
            print(f"  Total: {stats['total']}")
            print(f"  Passed: {stats['passed']} ({pass_rate:.1f}%)")
            print(f"  Failed: {stats['failed']}")
        
        # Overall statistics
        total = len(self.results)
        total_passed = sum(1 for r in self.results if r.test_report.passed)
        total_failed = total - total_passed
        overall_pass_rate = (total_passed / total * 100) if total > 0 else 0
        
        print(f"\n{'='*80}")
        print(f"Overall: {total_passed}/{total} passed ({overall_pass_rate:.1f}%)")
        print("="*80 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Run experiments to evaluate the impact of different prompts on benchmarks"
    )
    parser.add_argument(
        "--benchmark",
        type=str,
        choices=["MBPP", "HumanEval"],
        required=True,
        help="Benchmark to use"
    )
    parser.add_argument(
        "--prompts",
        type=str,
        nargs="+",
        help="Prompt template names to test (default: all available)",
    )
    parser.add_argument(
        "--provider",
        type=str,
        choices=["openai", "anthropic", "gemini", "deepseek", "openrouter"],
        default="openai",
        help="Model provider: openai, anthropic, gemini, deepseek, or openrouter (default: openai)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-4o-mini-2024-07-18",
        help="Model name (e.g. gpt-4o-mini, claude-3-5-sonnet, gemini-2.0-flash, deepseek-chat, openai/gpt-4o-mini)",
    )
    parser.add_argument(
        "--max-tokens",
        dest="max_tokens",
        type=int,
        default=4096,
        help="Max output tokens for anthropic/gemini/deepseek (default: 4096)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Sampling temperature (0-2)"
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=1,
        help="Number of samples per instance-prompt combination"
    )
    parser.add_argument(
        "--max-instances",
        type=int,
        default=None,
        help="Maximum number of instances to process (for testing)"
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=10,
        help="Maximum number of parallel workers for code generation"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results",
        help="Output directory or file prefix for results (default: 'results' directory)"
    )
    parser.add_argument(
        "--prompt-dir",
        type=str,
        default="prompt",
        help="Directory containing prompt templates"
    )
    
    args = parser.parse_args()
    
    # Validate temperature
    if not 0 <= args.temperature <= 2:
        print("Error: Temperature must be between 0 and 2")
        return 1
    
    # Load benchmark
    print(f"Loading {args.benchmark} benchmark...")
    if args.benchmark == "MBPP":
        benchmark = MBPP().load_benchmark()
    elif args.benchmark == "HumanEval":
        benchmark = HumanEval().load_benchmark()
    else:
        print(f"Error: Unknown benchmark {args.benchmark}")
        return 1
    
    print(f"Loaded {len(benchmark.data)} instances")
    
    # Load prompt templates
    print(f"Loading prompt templates from {args.prompt_dir}...")
    prompt_generator = PromptGenerator(args.prompt_dir)
    
    if args.prompts:
        prompt_templates = args.prompts
        # Validate all requested templates exist
        available = prompt_generator.list_templates()
        invalid = [p for p in prompt_templates if p not in available]
        if invalid:
            print(f"Error: Invalid prompt templates: {invalid}")
            print(f"Available templates: {available}")
            return 1
    else:
        prompt_templates = prompt_generator.list_templates()
    
    print(f"Using prompt templates: {prompt_templates}")
    
    # Initialize code generator
    code_generator = CodeGenerator(
        provider=args.provider,
        model=args.model,
        temperature=args.temperature,
        max_workers=args.max_workers,
        max_tokens=args.max_tokens,
    )
    print(f"Using {args.provider} model: {args.model}")
    
    # Run experiment
    runner = ExperimentRunner(
        benchmark=benchmark,
        prompt_generator=prompt_generator,
        code_generator=code_generator,
        num_samples=args.num_samples
    )
    
    results = runner.run_experiment(
        prompt_templates=prompt_templates,
        max_instances=args.max_instances
    )
    
    # Save and summarize results
    runner.save_results(args.output)
    runner.print_summary()
    
    return 0


if __name__ == "__main__":
    exit(main())

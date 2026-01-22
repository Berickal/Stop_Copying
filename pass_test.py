#!/usr/bin/env python

from dataclasses import dataclass
import sys
import os
import tempfile
import subprocess
import time
import re

@dataclass
class TestReport:
    passed : bool
    functional_error : bool
    runtime_error : bool
    message : str

def remove_comments(response: str) -> str:
    """
    Remove comments from the code response.
    
    Args:
        response (str): The code response to clean.
        
    Returns:
        str: The code response without comments.
    """
    lines = response.splitlines()
    cleaned_lines = []
    for line in lines:
        if not line.strip().startswith("#"):
            cleaned_lines.append(line)
    #remove docstrings
    cleaned_lines = [re.sub(r'"""(.*?)"""', '', line, flags=re.DOTALL) for line in cleaned_lines]

    return "\n".join(cleaned_lines).strip()

def clean_code(response: str) -> str:
    """
    Clean the code response by removing leading and trailing whitespace.
    
    Args:
        response (str): The code response to clean.
        
    Returns:
        str: The cleaned code response.
    """
    if "```python" in response:
        response = response.split("```python")[1]
    if "```" in response:
        response = response.split("```")[0]
    response = remove_comments(response)
    return response.strip()

def remove_duplicate(response: str, ref_output: str) -> str:
    """
    Remove duplicate code patterns from response based on reference output.
    
    Args:
        response (str): The code response to clean.
        ref_output (str): The reference output to compare against.
        
    Returns:
        str: The cleaned code response.
    """
    # Simple implementation: if response contains ref_output, extract only the new parts
    # This is a placeholder - adjust based on actual requirements
    if ref_output and ref_output in response:
        # Try to extract only the function definition if it's duplicated
        lines = response.splitlines()
        seen = set()
        cleaned = []
        for line in lines:
            line_stripped = line.strip()
            if line_stripped and line_stripped not in seen:
                cleaned.append(line)
                if line_stripped.startswith('def '):
                    seen.add(line_stripped)
        return "\n".join(cleaned)
    return response

def update_test_name(response : str, test : str) -> str:
    """
    Update the test name in the response code.
    
    Args:
        response (str): The code response from the LLM.
        test (str): The test to be updated.
        
    Returns:
        str: The updated code with the new test name.
    """
    function_name = response.rsplit('def ', 1)[-1].split('(', 1)[0].strip()
    test_name = test.split("assert", 1)[1].split("(", 1)[0].strip()
    if function_name not in test:
        test = test.replace(test_name, function_name)
    return test

def run_test(response : str, 
                               tests : str, 
                               timeout : int = 10, 
                               programming_language : str = "python", 
                               ref_output : str = "", 
                               hard_clean : bool = False) -> TestReport:
    response = clean_code(response)
    if hard_clean:
        response = remove_duplicate(response, ref_output)

    if programming_language == "python":
        tests = update_test_name(response, tests)
        with tempfile.NamedTemporaryFile(suffix=".py", delete=False, mode='w') as temp_file:
            combined_code = f"{response}\n\n# Tests\n{tests}"
            temp_file.write(combined_code)
            temp_file_path = temp_file.name
        
        try:
            start_time = time.time()
            result = subprocess.run(
                [sys.executable, temp_file_path],
                capture_output=True,
                text=True,
                timeout=timeout
            )
            end_time = time.time()
            
            if result.returncode == 0:
                return TestReport(
                    passed=True,
                    functional_error=False,
                    runtime_error=False,
                    message=f"All tests passed successfully.\nOutput: {result.stdout}"
                )
            else:
                if "AssertionError" in result.stderr or "assert" in result.stderr:
                    return TestReport(
                        passed=False,
                        functional_error=True,
                        runtime_error=False,
                        message=f"Test assertion failed: {result.stderr}"
                    )
                else:
                    return TestReport(
                        passed=False,
                        functional_error=False,
                        runtime_error=True,
                        message=f"Code execution error: {result.stderr}"
                    )
                    
        except subprocess.TimeoutExpired:
            return TestReport(
                passed=False,
                functional_error=False,
                runtime_error=True,
                message="Test timed out"
            )
        except Exception as e:
            return TestReport(
                passed=False,
                functional_error=False,
                runtime_error=True,
                message=f"Runtime error: {str(e)}"
            )
        finally:
            if os.path.exists(temp_file_path):
                os.remove(temp_file_path)
                
    else:
        return TestReport(
            passed=False,
            functional_error=True,
            runtime_error=False,
            message=f"Unsupported programming language: {programming_language}"
        )
    

def evaluate_mbbp_instance(response : str, tests : list[str], timeout : int = 10, ref_output : str = "") -> TestReport:
    """
    Evaluate a MBPP instance by running the provided code against the tests.
    
    Args:
        response (str): The code response from the LLM.
        tests (str): The test cases to be executed.
        timeout (int): Time limit for test execution in seconds.
        
    Returns:
        TestReport: A report indicating whether the tests passed, and any errors encountered.
    """
    return run_test(response, "\n".join(tests).replace('"None"', 'None'), timeout, programming_language="python", ref_output=ref_output)

def evaluate_human_eval_instance(response : str, tests : str, timeout : int = 10, ref_output : str = "") -> TestReport:
    """
    Evaluate a HumanEval instance by running the provided code against the tests.
    Args:
        response (str): The code response from the LLM.
        tests (str): The test cases to be executed.
        timeout (int): Time limit for test execution in seconds.
    Returns:
        TestReport: A report indicating whether the tests passed, and any errors encountered.
    """
    assert_tests = tests.split("def check(candidate):")[1]
    return run_test(response, assert_tests.replace("    ", ""), timeout, programming_language="python", ref_output=ref_output)
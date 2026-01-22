#!/usr/bin/env python

from datasets import load_dataset
from typing import override, Optional, Dict, List
from dataclasses import dataclass
from abc import ABC, abstractmethod

@dataclass
class Instance:
    """
        Represents a single instance of a task for benchmarking an LLM.
    """
    input : str
    ref_output : str
    metadata : Optional[Dict[str, str]]


@dataclass
class Benchmark(ABC):
    """
        Represents a benchmark for evaluating an LLM task.
    """
    name : str
    publisher : str
    url : str
    data : List[Instance] = None
    type : str = "CODE_SYNTHESIS"

    @abstractmethod
    def map_to_instance(self, data: any) -> Instance:
        """
            Maps raw data to an Instance.
        """
        pass

    @abstractmethod
    def load_benchmark(self) -> 'Benchmark':
        """
            Loads the benchmark data.
        """
        pass

###################################
# BENCHMARKS LOADER
###################################

class MBPP(Benchmark):
    """
    MBPP benchmark for evaluating code generation tasks.
    This benchmark is based on the MBPP dataset, which contains Python programming tasks
    and their corresponding solutions.
    """
    def __init__(self):
        super().__init__("MBPP", 
                         "Google Research Group", 
                         "https://github.com/google-research/google-research/tree/master/mbpp",
                         [])
        
    @override
    def map_to_instance(self, data) -> Instance:
        return Instance(
            input=self.get_instruction_and_signature(data["text"], data["code"]),
            ref_output=data["code"],
            metadata={
                "programming_language": "python",
                "tests": data["test_list"],
                "name": data["task_id"]
            }
        )
    
    @override
    def load_benchmark(self) -> 'Benchmark':
        ds_train = load_dataset("google-research-datasets/mbpp", split="train")
        df_test = load_dataset("google-research-datasets/mbpp", split="test")
        self.data = [self.map_to_instance(data) for data in ds_train] + [self.map_to_instance(data) for data in df_test]
        self.data = self.data
        return self
    

    def get_instruction_and_signature(self, instruction: str, ref_output: str) -> str:
        """
        Extracts the function signature from the reference output if available,
        and combines it with the instruction.
        Args:
            instruction (str): The instruction text.
            ref_output (str): The reference output containing the function signature.
        Returns:
            str: The instruction combined with the function signature if available,
                 otherwise an empty string.
        """
        if "def " in ref_output:
            soluce = ref_output.rsplit("def ", 1)[-1].split("\n")[0]
            return instruction + "\ndef " + soluce.strip()
        return ""
    


class HumanEval(Benchmark):
    """
    HumanEval benchmark for evaluating code generation tasks.
    This benchmark is based on the HumanEval dataset, which contains Python programming tasks
    and their corresponding solutions.
    """
    def __init__(self):
        super().__init__("HumanEval",
                         "OpenAI", 
                         "https://github.com/openai/human-eval",
                            [])
    @override
    def map_to_instance(self, data) -> Instance:
        return Instance(
            input=data["prompt"],
            ref_output=data["canonical_solution"],
            metadata={
                "programming_language" : "python",
                "tests" : data["test"],
                "name" : data["task_id"]
            }
        )
    
    @override
    def load_benchmark(self) -> 'Benchmark':
        ds = load_dataset("openai/openai_humaneval", split="test")
        self.data = [self.map_to_instance(data) for data in ds]
        return self
    

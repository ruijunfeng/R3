from dataclasses import dataclass, field
from typing import Dict


rewriter_prompt_template = """Given a code snippet that contains a vulnerability:
{func}

Its corresponding fix patch is:
{patch}

Task: Produce a clear, concise explanation of *why* the given code snippet is vulnerable.

Instructions:
- Do NOT quote, reproduce, or cite any content from fix patch. You may only use fix patch conceptually to explain what is the vulnerability.
- Explain the root cause (bug/logic/assumption) that leads to the vulnerability.
- Describe attacker-controlled inputs or conditions that would trigger the vulnerability.
- Explain the likely impact (data disclosure, privilege escalation, DoS, etc.).
- Give a high-level assessment of exploitability (Low / Medium / High) and why. Do NOT provide step-by-step exploit instructions, PoC code, or commands.
- Output in short paragraphs with a one-line summary at top.

Start by giving a one-line concise summary of the vulnerability, then the rest.
"""


retriever_query_instruction = {
    "explanation": "Given an explanation of why a code snippet is vulnerable, retrieve the relevant CWE names that match the query.",
    "code": "Given a vulnerable code snippet and its corresponding fix patch, retrieve the relevant CWE names that match the query.",
}


reranker_prompt_template_explanation = """Given a code snippet that contains a vulnerability:
{func}

The corresponding fix patch is:
{patch}

Explanation of why the code snippet is vulnerable:
{explanation}

Which of the following CWE names best matches the vulnerability described above?
A. {cwe_1}
B. {cwe_2}
"""
reranker_prompt_template_code = """Given a code snippet that contains a vulnerability:
{func}

The corresponding fix patch is:
{patch}

Which of the following CWE names best matches the vulnerability described above?
A. {cwe_1}
B. {cwe_2}
"""
reranker_prompt_template = {
    "explanation": reranker_prompt_template_explanation,
    "code": reranker_prompt_template_code,
}
reranker_answer_template = "The answer is:\n"


@dataclass
class R3Config():
    """
    This is the configuration class to store the configuration of a rewriter, retriever, and reranker.
    """
    model_names: Dict = field(
        default_factory=lambda: {
            "rewriter": "Qwen/Qwen2.5-Coder-7B-Instruct",
            "retriever": "Qwen/Qwen3-Embedding-8B",
            "reranker": "Qwen/Qwen2.5-Coder-7B-Instruct",
        },
        metadata={"help": "Name of the model to use for each stage."},
    )
    # rewriter config
    rewriter_prompt_template: str = field(
        default=rewriter_prompt_template,
        metadata={"help": "The prompt template for rewriter."}
    )
    max_new_tokens: int = field(
        default=32768,
        metadata={"help": "The maximum number of tokens to generate for rewriter."},
    )
    seed: int = field(
        default=42,
        metadata={"help": "Random seed used to ensure reproducibility for rewriter."}
    )
    # retriever config
    retriever_query_instruction: Dict = field(
        default_factory=lambda:retriever_query_instruction,
        metadata={"help": "The query instruction for retriever."}
    )
    # reranker config
    reranker_prompt_template: Dict = field(
        default_factory=lambda:reranker_prompt_template,
        metadata={"help": "The prompt template for reranker."}
    )
    reranker_answer_template: str = field(
        default=reranker_answer_template,
        metadata={"help": "The answer template for reranker during constrained decoding."}
    )
    num_candidates: int = field(
        default=5,
        metadata={"help": "The number of candidates to consider for reranking."}
    )
    # dataset processing
    max_func_tokens: int = field(
        default=1024,
        metadata={"help": "The maximum number of input tokens of the function."},
    )
    min_func_tokens: int = field(
        default=64,
        metadata={"help": "The minimum number of input tokens of the function."},
    )
    num_classes: int = field(
        default=25,
        metadata={"help": "The number of most frequent vulnerability types to consider."},
    )

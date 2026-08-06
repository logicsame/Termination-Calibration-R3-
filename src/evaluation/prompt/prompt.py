# ============================================================================
# PROMPT FORMATTER
# ============================================================================

class PromptFormatter:
    """Create consistent prompts across all models"""

    @staticmethod
    def format(question: str, task_type: str = "math") -> str:
        """
        Format question with explicit instructions for step-by-step reasoning.

        CRITICAL: This prompt MUST be identical for ALL models to ensure
        fair comparison of reasoning approaches.
        """

        if task_type == "math":
            return f"""Problem: {question}\n\nSolution (put your FINAL answer in \\boxed{{}} at the END):"""

        elif task_type == "multiple_choice":
            return f"""Question: {question}\n\nChoose the correct option (A, B, C, or D). put your FINAL answer in \\boxed{{}} at the END):"""

        elif task_type == "commonsense":
            return f"""Problem: {question}\n\nSolution (put your FINAL answer in \\boxed{{}} at the END):"""

        else:
            return question
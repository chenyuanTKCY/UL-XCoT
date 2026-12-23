########################################################################
#
# @author : Chenyuan Zhang
# @when : Winter Semester 2025/2026
# @where : Harbin Institute of Technology
# @title : Answer judge by a LLM
# @component: utils
# @file : answer_judge.py
#
#########################################################################

from .settings import settings, require
import openai
import re
from openai import OpenAI

class answerJudge:
    def __init__(self, model_name:str = settings["judge_model"],  api_key: str = None):
        self.model_name = model_name
        self.api_key = api_key


    def get_answer(self, pred: str, answer: str) -> int:
        client = OpenAI(
            api_key=self.api_key)
        instruction = f"""As a mathematics expert, compare these two mathematical answers:

        Answer A: {pred}
        Answer B: {answer}

        Determine if Answer A is mathematically equivalent to Answer B. Consider:
        - Numerical equality for exact values
        - Algebraic equivalence for expressions
        - Simplified forms and different representations
        - Common mathematical identities

        If they are equivalent, respond with "1". If not equivalent, respond with "0".
        Provide only the number as your response."""

        messages = [{"role": "user", "content": instruction}]

        require("judge_temperature", "judge_top_p")
        try:
            completion = client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=settings["judge_temperature"],
                top_p=settings["judge_top_p"],
            )

            content = completion.choices[0].message.content.strip()

            if content in ['1', '0']:
                return int(content)
            else:
                numbers = re.findall(r'\b[01]\b', content)
                if numbers:
                    return int(numbers[-1])
                else:
                    print("Unexpected judge response.")
                    return 0

        except Exception as e:
            print(f"API Error: {e}")
            return 0

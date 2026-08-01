import os
from typing import Generator, Union
from dotenv import load_dotenv
from groq import Groq
from pathlib import Path
from jinja2 import Environment, FileSystemLoader
from db import Recipe

TEMPLATES_DIR = Path(__file__).parent / "templates"
env = Environment(
    loader=FileSystemLoader(TEMPLATES_DIR), trim_blocks=True, lstrip_blocks=True
)


class GroqAssistant:
    def __init__(self, default_model: str = "llama-3.3-70b-versatile"):
        """
        Initializes the Groq client by loading environment variables.
        """
        # Load .env file automatically on instantiation
        load_dotenv()

        # Verify the key exists before attempting to connect
        if not os.getenv("GROQ_API_KEY"):
            raise ValueError("GROQ_API_KEY not found. Please check your .env file.")

        self.client = Groq()
        self.default_model = default_model
        try:
            with open("instruction.txt", "r", encoding="utf-8") as f:
                instruction = f.read()
        except FileNotFoundError:
            raise FileNotFoundError(
                "Make sure 'instruction.txt' is placed in the same directory as this script."
            )
        self.instruction = instruction

    def generate(
        self, prompt: str, model: str = None, temperature: float = 0.5
    ) -> Union[str, Generator[str, None, None]]:
        """
        Generates text using the Groq endpoint.
        Supports both standard text strings and token streaming.
        """
        # Fall back to default constructor model if none is specified at runtime
        active_model = model or self.default_model
        try:
            with open("summarize_instruction.txt", "r", encoding="utf-8") as f:
                system_instruction = f.read()
        except FileNotFoundError:
            raise FileNotFoundError(
                "Make sure 'summarize_instruction.txt' is placed in the same directory as this script."
            )
        messages = [
            {"role": "system", "content": self.instruction + system_instruction},
            {"role": "user", "content": prompt},
        ]

        # Handle standard non-streaming response
        response = self.client.chat.completions.create(
            model=active_model, messages=messages, temperature=temperature, stream=False
        )
        return response.choices[0].message.content

    def answer_question(
        self,
        question: str,
        recipes: list[Recipe],
        history: list[dict] | None = None,
        temperature: float = 0.3,
    ) -> str:
        """Answer a natural-language question grounded in the given recipes
        (already retrieved by embeddings.search -- this function does no
        retrieval itself). `history` (optional) is recent Q&A turns from this
        user, oldest first, so pronouns like "it" / "this one" can be
        understood -- but the model is instructed to still only pull facts
        from `recipes`, never from its own earlier answers.
        """
        template = env.get_template("answer_prompt.j2")
        prompt = template.render(
            question=question, recipes=recipes, history=history or []
        )
        completion = self.client.chat.completions.create(
            model=self.default_model,
            messages=[{"role": "system", "content": self.instruction}, {"role": "user", "content": prompt}],
            temperature=temperature,
        )
        return completion.choices[0].message.content

    def plan(self, question: str, history: list[dict] | None) -> str:
        """Turn a context-dependent follow-up ("ทำยังไง") into a standalone
        search query ("น้ำตกหมูแซ่บทำยังไง") using recent conversation history.

        This runs BEFORE embedding the question for vector search -- it's
        what fixes "the bot doesn't understand context" for follow-ups,
        since embedding "ทำยังไง" alone has no signal pointing to any recipe.

        If there's no history yet, or the question is already standalone,
        this is a cheap no-op call that returns the question essentially
        unchanged.
        """
        if not history:
            return question

        template = env.get_template("rewrite_prompt.j2")
        prompt = template.render(question=question, history=history)

        completion = self.client.chat.completions.create(
            model=self.default_model,
            messages=[
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,  # deterministic: this is a mechanical rewrite, not a creative task
        )
        rewritten = completion.choices[0].message.content.strip()
        return rewritten if rewritten else question

# services/llm_service.py

from pydantic_ai import Agent
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.providers.google import GoogleProvider

from schemas.base_models import LLMResponse


class GeminiLLMAgent:
    """
    Simple PydanticAI agent wrapper for Gemini.
    Now supports callbacks for UI progress monitoring.
    """

    def __init__(
        self,
        model_name: str,
        api_key: str,
        system_prompt: str = "",
        callbacks: list = None,
    ):
        self.callbacks = callbacks or []

        # Create provider + model
        self.provider = GoogleProvider(api_key=api_key)
        self.model = GoogleModel(model_name, provider=self.provider)

        # Create agent
        self.agent = Agent(
            model=self.model,
            output_type=LLMResponse,
            system_prompt=system_prompt
        )

    # -----------------------------------------------------------
    # Internal helper to notify callbacks
    # -----------------------------------------------------------
    def _callback(self, event: str, payload: dict):
        for cb in self.callbacks:
            try:
                cb.on_event("llm", event, payload)
            except:
                pass

    # -----------------------------------------------------------
    # SEND PROMPT
    # -----------------------------------------------------------
    def send_text_prompt(self, prompt: str) -> LLMResponse:
        """
        Sends a text prompt to Gemini and returns LLMResponse.
        """

        # Notify start
        self._callback("start", {"prompt": prompt})

        try:
            result = self.agent.run_sync(prompt)

            # Notify end
            self._callback("end", {"output": result.output})

            return result.output

        except Exception as e:

            # Notify error
            self._callback("error", {"error": str(e)})

            print(f"LLM ERROR: {e}")
            return LLMResponse(
                answer="LLM error occurred.",
                references=[],
                raw_model_output={"error": str(e)}
            )

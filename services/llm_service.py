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
    # Internal helper to notify callbacks (sync wrappers)
    # -----------------------------------------------------------
    def _callback(self, event: str, payload: dict):
        """
        Map simple events to the PipelineCallback sync wrappers.
        Supported events: "start", "end", "error", "stream" (token)
        """
        for cb in self.callbacks:
            try:
                # start / end / error: use log-like notifications
                if event == "start":
                    # payload contains prompt
                    cb.sync_on_log(f"[LLM] start: {payload.get('prompt', '')[:200]}")
                elif event == "end":
                    # payload may contain model output summary
                    out = payload.get("output", "")
                    cb.sync_on_log(f"[LLM] end: output length={len(str(out))}")
                elif event == "error":
                    cb.sync_on_log(f"[LLM] error: {payload.get('error')}")
                elif event == "stream":
                    # streaming token -> call llm stream callback
                    token = payload.get("token", "")
                    cb.sync_on_llm_stream(token)
                else:
                    # generic log fallback
                    cb.sync_on_log(f"[LLM] {event}: {payload}")
            except Exception:
                # Do not let callback errors break LLM flow
                try:
                    # best-effort: fallback to a plain print
                    print("LLM callback failed", event, payload)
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

            # result.output should be an instance of LLMResponse (by Agent config)
            # Notify end
            self._callback("end", {"output": result.output})

            return result.output

        except Exception as e:
            # Notify error
            err_msg = f"{type(e).__name__}: {str(e)}"
            self._callback("error", {"error": err_msg})

            # Log server-side
            print(f"LLM ERROR: {err_msg}")

            # Return a safe, descriptive LLMResponse (no unknown kwargs)
            return LLMResponse(
                answer=f"LLM error: {err_msg}",
                references=[]
            )


import json
import time
import urllib.request
import urllib.error


class LLMEngine:

    MODELS = {
        "qwen": "qwen3:4b-instruct-2507-q4_K_M",
        "llama": "llama3.2:3b",
        "gemma": "gemma3:4b"
    }

    def __init__(self):

        self.base_url = "http://127.0.0.1:11434"

    def available_models(self):

        return [
            {
                "id": key,
                "name": value
            }
            for key, value in self.MODELS.items()
        ]

    def installed_models(self):

        with urllib.request.urlopen(
            self.base_url + "/api/tags",
            timeout=10
        ) as response:

            data = json.loads(response.read())

        return [
            item["name"]
            for item in data.get("models", [])
        ]

    def generate(
        self,
        prompt,
        model="qwen",
        system_prompt=None,
        temperature=0.2,
        max_tokens=512,
        seed=42
    ):

        if model not in self.MODELS:

            raise ValueError(
                f"Unsupported model: {model}"
            )

        if not system_prompt:

            system_prompt = (
                "You are SkillBridge AI, an academic "
                "and career development assistant. "
                "Provide accurate, practical and "
                "evidence-based guidance. "
                "Do not invent qualifications, "
                "courses or employer requirements. "
                "Clearly identify uncertainty."
            )

        payload = {
            "model": self.MODELS[model],
            "prompt": prompt,
            "system": system_prompt,
            "stream": False,
            "keep_alive": 0,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "num_ctx": 4096,
                "seed": seed
            }
        }

        request = urllib.request.Request(
            self.base_url + "/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json"
            },
            method="POST"
        )

        started = time.perf_counter()

        try:

            with urllib.request.urlopen(
                request,
                timeout=600
            ) as response:

                data = json.loads(response.read())

            elapsed = time.perf_counter() - started

            generated_tokens = data.get(
                "eval_count", 0
            )

            evaluation_duration = data.get(
                "eval_duration", 0
            ) / 1e9

            tokens_per_second = (
                generated_tokens / evaluation_duration
                if evaluation_duration > 0
                else 0
            )

            return {
                "success": True,
                "model": model,
                "model_name": self.MODELS[model],
                "response": data.get("response", ""),
                "execution_time": round(elapsed, 4),
                "input_tokens": data.get(
                    "prompt_eval_count", 0
                ),
                "output_tokens": generated_tokens,
                "tokens_per_second": round(
                    tokens_per_second, 2
                ),
                "model_loading_seconds": round(
                    data.get("load_duration", 0) / 1e9,
                    4
                ),
                "done_reason": data.get("done_reason"),
                "temperature": temperature,
                "seed": seed
            }

        except Exception as error:

            return {
                "success": False,
                "model": model,
                "model_name": self.MODELS[model],
                "response": "",
                "error": str(error),
                "execution_time": round(
                    time.perf_counter() - started,
                    4
                )
            }


if __name__ == "__main__":

    engine = LLMEngine()

    print("=" * 60)
    print("SKILLBRIDGE AI — LLM ENGINE")
    print("=" * 60)

    installed = engine.installed_models()

    for model in engine.available_models():

        status = (
            "AVAILABLE"
            if model["name"] in installed
            else "NOT FOUND"
        )

        print(model["name"], ":", status)

    print("\nMODEL CONNECTIVITY CHECK COMPLETE")

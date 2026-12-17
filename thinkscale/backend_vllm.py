from thinkscale.backend_http import HTTPBackend, RemoteBackendError


class VLLMBackend(HTTPBackend):
    def tokenize(self, messages: list[dict[str, str]]) -> list[int]:
        response = self._call("/tokenize", messages=messages, add_generation_prompt=True, add_special_tokens=False)
        tokens = response.get("tokens")
        if (
            not isinstance(tokens, list) or not tokens or response.get("count") != len(tokens)
            or any(type(token) is not int or not 0 <= token < 2**32 for token in tokens)
        ):
            raise RemoteBackendError("vLLM did not return an exact prepared token sequence")
        return tokens

    def generate(self, tokens: list[int], max_tokens: int, seed: int) -> dict:
        return self.complete(tokens, max_tokens, seed)

    def complete(self, tokens: list[int], max_tokens: int, seed: int, *, allowed_token: int | None = None) -> dict:
        constraints = {} if allowed_token is None else {"allowed_token_ids": [allowed_token]}
        response = self._call(
            "/v1/completions", prompt=tokens, max_tokens=max_tokens, seed=seed, n=1, stream=False,
            add_special_tokens=False, return_token_ids=True, temperature=0.7, top_p=0.95, **constraints,
        )
        try:
            usage = response["usage"]
            input_count, output_count = usage["prompt_tokens"], usage["completion_tokens"]
            if any(type(value) is not int or not 0 <= value < 2**32 for value in (input_count, output_count)):
                raise ValueError("invalid usage")
            choice, = response["choices"]
            finish = choice["finish_reason"]
            candidate = choice["text"]
            if finish not in {"stop", "length"} or not isinstance(candidate, str):
                raise ValueError("missing terminal completion")
        except (KeyError, TypeError, ValueError) as error:
            raise RemoteBackendError("vLLM returned no valid terminal usage receipt") from error
        output_ids = choice.get("token_ids")
        violation = (
            choice.get("prompt_token_ids") != tokens or not isinstance(output_ids, list)
            or len(output_ids) != output_count or usage.get("total_tokens") != input_count + output_count
        )
        # Forward measured counts even on a contract fault so the ledger can
        # quarantine this batch instead of treating the usage as successful.
        return {
            "candidate": candidate, "input_tokens": input_count, "generated_tokens": output_count,
            "finish_reason": finish, "backend_contract_violation": violation,
        }

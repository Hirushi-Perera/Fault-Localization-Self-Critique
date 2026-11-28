"""
Run Agentless repair with a higher answer-length limit, without editing Agentless.

Agentless hard-codes max_tokens=1024 for repair (repair.process_loc). With the 7B model some
answers are cut off mid-edit because the model copies long functions into its SEARCH block.
This wrapper swaps in a make_model that uses --max_tokens instead, then runs Agentless's own
repair.main() with every other argument passed through unchanged. At temperature 0 the first
1024 tokens are the same as before; the model is only allowed to finish.

It also raises the OpenAI client's request timeout (see REQUEST_TIMEOUT), so it is used with
--max_tokens 1024 (Agentless's default) when only the timeout is needed, e.g. for several
sampled answers in run_repair_samples.ps1.

Usage (agentless env, from the Agentless folder): same arguments as agentless.repair.repair,
plus --max_tokens N. See run_repair_longer.ps1 and run_repair_samples.ps1.
"""
import sys

import openai

import agentless.repair.repair as repair

# The OpenAI client Agentless uses gives up after 600 s, then retries the same request.
# On CPU (~3 tokens/s) a 2048-token answer takes ~12 min, so every attempt timed out and
# retried forever. Allow up to an hour per request instead.
REQUEST_TIMEOUT = 3600


def main():
    argv = sys.argv[1:]
    i = argv.index("--max_tokens")
    max_tokens = int(argv[i + 1])
    del argv[i:i + 2]
    sys.argv = [sys.argv[0]] + argv

    make_model = repair.make_model

    def longer(*args, **kwargs):
        kwargs["max_tokens"] = max_tokens
        return make_model(*args, **kwargs)

    client = openai.OpenAI

    def patient_client(*args, **kwargs):
        kwargs.setdefault("timeout", REQUEST_TIMEOUT)
        return client(*args, **kwargs)

    repair.make_model = longer
    openai.OpenAI = patient_client      # Agentless builds its client as openai.OpenAI(...)
    repair.main()


if __name__ == "__main__":
    main()

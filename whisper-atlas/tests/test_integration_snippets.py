"""Execute generated curl and Python snippets against real golden CUDA inference."""
import json
import subprocess
import sys
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "whispercli"))

import torch

from atlas.api.openai_http import create_openai_server
from atlas.api.routes_openai import format_chat_prompt
from atlas.backends.torch_cuda_model import TorchCudaModel
from atlas.sources.factory import open_tensor_source
from whispercli.providers import chat_completion


class IntegrationSnippetsTests(unittest.TestCase):
    def test_generated_commands_execute_golden_inference(self):
        if not torch.cuda.is_available():
            self.skipTest("requires real CUDA inference")
        source = open_tensor_source(ROOT / "fixtures" / "golden_llama_tiny" / "single_safetensors")
        model = TorchCudaModel.from_source(source, device="cuda:0")

        def generate(prompt, params):
            ids = list(prompt.encode("utf-8"))
            for token in model.generate_greedy(ids, int(params["max_tokens"])):
                yield f"<{token}>"

        server = create_openai_server(model_provider=[{"id": "golden"}], generate_fn=generate)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            prompt = "Hello 'quoted' model!"
            options = {"model": "golden", "prompt": prompt, "maxTokens": 4,
                       "baseUrl": f"http://127.0.0.1:{server.server_address[1]}"}
            process = subprocess.run(
                ["node", str(ROOT / "dashboard" / "js" / "snippets.js"),
                 "--json", json.dumps(options)], capture_output=True, text=True,
                check=True, timeout=20,
            )
            snippets = json.loads(process.stdout)
            ids = list(format_chat_prompt([{"role": "user", "content": prompt}]).encode("utf-8"))
            expected = "".join(f"<{token}>" for token in model.generate_greedy(ids, 4))
            curl = subprocess.run(
                ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", snippets["curl"]],
                capture_output=True, text=True, check=True, timeout=30,
            )
            self.assertEqual(json.loads(curl.stdout)["choices"][0]["message"]["content"], expected)
            python = subprocess.run(
                [sys.executable, "-c", snippets["python"]], capture_output=True,
                text=True, check=True, timeout=30,
            )
            self.assertEqual(python.stdout.strip(), expected)
            local_model = f"local:{options['baseUrl']}/v1#golden"
            response = chat_completion(local_model, [{"role": "user", "content": prompt}],
                                       temperature=0, max_tokens=4)
            self.assertEqual(response["choices"][0]["message"]["content"], expected)
            self.assertIn(local_model, snippets["whispercli"])
            self.assertIn("Hello ''quoted'' model!", snippets["whispercli"])
            print("generated curl, OpenAI SDK and local WhisperCLI provider:", expected)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(5)
            del model
            source.close()
            torch.cuda.empty_cache()

    def test_reject_nonlocal_endpoint_before_any_network_request(self):
        with self.assertRaises(ValueError):
            chat_completion("local:https://example.com/v1#golden", [])
        with self.assertRaises(ValueError):
            chat_completion("local:http://user:password@127.0.0.1/v1#golden", [])
        code = (
            "const s=require(process.argv[1]);"
            "for(const baseUrl of ['https://example.com','http://user:pass@localhost']) {"
            "let rejected=false;try{s.generate({model:'golden',baseUrl});}"
            "catch(e){rejected=true;}if(!rejected)throw Error('accepted remote endpoint');}"
        )
        subprocess.run(["node", "-e", code, str(ROOT / "dashboard" / "js" / "snippets.js")],
                       check=True, timeout=20)


def main():
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(IntegrationSnippetsTests)
    )
    if not result.wasSuccessful() or result.skipped:
        return 1
    print("ATLAS-265 PASS: generated curl executes real inference; SDK and local WhisperCLI agree")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

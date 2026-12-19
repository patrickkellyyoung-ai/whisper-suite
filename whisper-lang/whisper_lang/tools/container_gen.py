import unittest

class DockerfileGenerator:
    def __init__(self, base_image="python:3.11-slim", port=8080, dependencies=None, app_cmd="whisper serve --port 8080"):
        if not base_image or not isinstance(base_image, str):
            raise ValueError("Invalid base image")
        if not isinstance(port, int) or port <= 0:
            raise ValueError("Invalid port")
        
        self.base_image = base_image
        self.port = port
        self.dependencies = dependencies or []
        self.app_cmd = app_cmd

    def generate(self):
        lines = [f"FROM {self.base_image}"]
        
        if self.dependencies:
            lines.append("RUN apt-get update && apt-get install -y --no-install-recommends \\")
            lines.append("    git \\")
            lines.append("    && pip install --no-cache-dir " + " ".join(self.dependencies) + " \\")
            lines.append("    && rm -rf /var/lib/apt/lists/*")
        else:
            lines.append("RUN pip install --no-cache-dir whisper")

        lines.append("WORKDIR /app")
        lines.append(f"EXPOSE {self.port}")
        lines.append(f"CMD {self.app_cmd}")
        
        return "\n".join(lines)

class TestDockerfileGenerator(unittest.TestCase):
    def test_valid_generation(self):
        gen = DockerfileGenerator(base_image="python:3.11-slim", port=8080, dependencies=["openai-whisper", "setuptools"])
        content = gen.generate()
        
        self.assertIn("FROM python:3.11-slim", content)
        self.assertIn("WORKDIR /app", content)
        self.assertIn("EXPOSE 8080", content)
        self.assertIn("CMD whisper serve --port 8080", content)
        self.assertIn("openai-whisper", content)

    def test_invalid_config(self):
        with self.assertRaises(ValueError):
            DockerfileGenerator(base_image="", port=8080)
        with self.assertRaises(ValueError):
            DockerfileGenerator(base_image="python:3.11-slim", port=-1)

if __name__ == "__main__":
    suite = unittest.TestLoader().loadTestsFromTestCase(TestDockerfileGenerator)
    result = unittest.TextTestRunner(verbosity=0).run(suite)
    if result.wasSuccessful():
        print("DOCKERFILE_GENERATOR_OK")

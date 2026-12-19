import os
import shutil
import tempfile

class TemplateGenerator:
    def __init__(self):
        self.templates = {
            'cli': {
                'main.whsp': 'import sys\n\nfn main() {\n    print("Hello from CLI");\n}\n\ncall main();'
            },
            'web-app': {
                'app.whsp': 'import web\n\nfn handler(req) {\n    return {status: 200, body: "Hello Web"};\n}\n\ncall web.serve(handler);'
            },
            'gui': {
                'ui.whsp': 'import gui\n\nfn main() {\n    let win = gui.create_window("App");\n    win.show();\n}\n\ncall main();'
            },
            'ai': {
                'model.whsp': 'import ai\n\nfn predict(data) {\n    return ai.infer("model.bin", data);\n}\n\ncall predict([1, 2, 3]);'
            },
            'native': {
                'core.whsp': 'import native\n\nfn entry() {\n    native.log("Native entry point");\n}\n\ncall entry();'
            },
            'library': {
                'lib.whsp': 'export fn helper() {\n    return 42;\n}'
            }
        }

    def generate(self, template_name, target_dir):
        if template_name not in self.templates:
            raise ValueError(f"Invalid template name: {template_name}")
        
        if not os.path.exists(target_dir):
            os.makedirs(target_dir)

        for filename, content in self.templates[template_name].items():
            file_path = os.path.join(target_dir, filename)
            with open(file_path, 'w') as f:
                f.write(content)

def test_template_generator():
    generator = TemplateGenerator()
    test_dir = tempfile.mkdtemp()

    try:
        # Test 1: Valid template generation
        generator.generate('cli', test_dir)
        cli_file = os.path.join(test_dir, 'main.whsp')
        assert os.path.exists(cli_file), "CLI file should exist"
        with open(cli_file, 'r') as f:
            content = f.read()
            assert 'print("Hello from CLI")' in content, "CLI content mismatch"

        # Test 2: Content keyword check
        generator.generate('ai', test_dir)
        ai_file = os.path.join(test_dir, 'model.whsp')
        assert os.path.exists(ai_file), "AI file should exist"
        with open(ai_file, 'r') as f:
            content = f.read()
            assert 'ai.infer' in content, "AI content mismatch"

        # Test 3: Error handling for invalid template
        try:
            generator.generate('invalid_type', test_dir)
            assert False, "Should have raised ValueError"
        except ValueError:
            pass

        # Test 4: Library template
        generator.generate('library', test_dir)
        lib_file = os.path.join(test_dir, 'lib.whsp')
        assert os.path.exists(lib_file), "Library file should exist"
        with open(lib_file, 'r') as f:
            content = f.read()
            assert 'export fn' in content, "Library content mismatch"

        print('TEMPLATE_GENERATOR_OK')
    finally:
        shutil.rmtree(test_dir)

if __name__ == "__main__":
    test_template_generator()

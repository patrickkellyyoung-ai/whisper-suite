import os
import subprocess
import unittest
import shutil

class TestDocgen(unittest.TestCase):
    def setUp(self):
        self.test_dir = os.path.abspath("test_output_dir")
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)
        os.makedirs(self.test_dir)
        
        self.wh_file = os.path.join(self.test_dir, "sample.wh")
        with open(self.wh_file, "w") as f:
            f.write("class MyClass:\n")
            f.write("    # This is a class docstring\n")
            f.write("    func my_func(a, b):\n")
            f.write("        # This is a function docstring\n")
            f.write("            pass\n")
            
        self.docgen_path = r"C:\Users\Kelly\Desktop\Projects\whisper_lang\whisper_lang\tools\docgen.py"

    def test_docgen_execution(self):
        result = subprocess.run(["python", self.docgen_path, self.wh_file, self.test_dir], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, f"docgen failed: {result.stderr}")
        
        md_path = os.path.join(self.test_dir, "index.md")
        html_path = os.path.join(self.test_dir, "index.html")
        
        self.assertTrue(os.path.exists(md_path), f"index.md was not created at {md_path}")
        self.assertTrue(os.path.exists(html_path), f"index.html was not created at {html_path}")
        
        with open(md_path, "r") as f:
            content = f.read()
            self.assertIn("MyClass", content)
            self.assertIn("my_func", content)

    def tearDown(self):
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)

if __name__ == "__main__":
    unittest.main(exit=False)
    print("TEST_DOCGEN_OK")

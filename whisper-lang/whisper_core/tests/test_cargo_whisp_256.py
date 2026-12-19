import subprocess, sys, unittest
class TestCargo(unittest.TestCase):
    def test_cargo(self):
        r = subprocess.run(['cargo', 'test'], cwd=r'C:\Users\Kelly\Desktop\Projects\whisper_lang\whisper_core', capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, msg=r.stdout + r.stderr)
if __name__ == '__main__': unittest.main(verbosity=2)

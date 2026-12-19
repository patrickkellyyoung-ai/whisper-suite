import unittest

class VersionChecker:
    def __init__(self, current_version: str, min_compatible_version: str = '0.1.0'):
        self.current_version = current_version
        self.min_compatible_version = min_compatible_version

    def _parse_version(self, version_str: str):
        return tuple(map(int, version_str.split('.')))

    def is_compatible(self) -> bool:
        try:
            return self._parse_version(self.current_version) >= self._parse_version(self.min_compatible_version)
        except (ValueError, AttributeError):
            return False

    def compare_to_target(self, target_version: str) -> str:
        curr = self._parse_version(self.current_version)
        targ = self._parse_version(target_version)

        if curr < targ:
            return f"Update available: {self.current_version} -> {target_version}. Please run 'pip install --upgrade whisper-lang' to upgrade."
        elif curr > targ:
            return f"Warning: Current version {self.current_version} is newer than target {target_version}."
        else:
            return "System is up to date."

    def check_system(self, target_version: str):
        print(f"Checking system version... Current: {self.current_version}")
        if not self.is_compatible():
            print(f"Error: Environment is incompatible. Minimum required: {self.min_compatible_version}")
            return False
        
        msg = self.compare_to_target(target_version)
        print(msg)
        return True

class TestVersionChecker(unittest.TestCase):
    def test_version_comparison(self):
        checker = VersionChecker('0.4.0', '0.1.0')
        self.assertTrue(checker.is_compatible())
        
        incompatible = VersionChecker('0.0.5', '0.1.0')
        self.assertFalse(incompatible.is_compatible())

    def test_upgrade_path_messaging(self):
        checker = VersionChecker('0.4.0', '1.0.0')
        msg = checker.compare_to_target('1.0.0')
        self.assertIn("Update available", msg)
        self.assertIn("0.4.0 -> 1.0.0", msg)

        checker_up = VersionChecker('2.0.0', '1.0.0')
        msg_up = checker_up.compare_to_target('1.0.0')
        self.assertIn("newer than target", msg_up)

        checker_same = VersionChecker('1.0.0', '1.0.0')
        msg_same = checker_same.compare_to_target('1.0.0')
        self.assertEqual(msg_same, "System is up to date.")

if __name__ == "__main__":
    # Run tests
    suite = unittest.TestLoader().loadTestsFromTestCase(TestVersionChecker)
    result = unittest.TextTestRunner(verbosity=0).run(suite)
    
    if result.wasSuccessful():
        # Demonstration of functionality
        print("--- Demo ---")
        vc = VersionChecker('0.4.0', '0.1.0')
        vc.check_system('1.0.0')
        print("------------")
        print("VERSION_CHECK_OK")
    else:
        print("Tests failed")

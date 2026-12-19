import json
import re
import sys
import os

class WhisperReviewer:
    def __init__(self, file_path):
        self.file_path = file_path
        self.issues = []

    def analyze(self):
        if not os.path.exists(self.file_path):
            return {"error": "File not found"}

        with open(self.file_path, 'r') as f:
            lines = f.readlines()

        self._check_infinite_loops(lines)
        self._check_uninitialized_vars(lines)
        self._check_bounds_and_overflows(lines)
        
        return {"file": self.file_path, "issues": self.issues}

    def _check_infinite_loops(self, lines):
        for i, line in enumerate(lines):
            # Heuristic: while(true) or while(1) without break
            if re.search(r'while\s*\(true\)', line) or re.search(r'while\s*\(1\)', line):
                has_break = False
                for j in range(i + 1, min(i + 10, len(lines))):
                    if 'break' in lines[j]:
                        has_break = True
                        break
                if not has_break:
                    self.issues.append({
                        "type": "POTENTIAL_INFINITE_LOOP",
                        "line": i + 1,
                        "severity": "HIGH",
                        "message": "Loop condition appears constant without visible break."
                    })

    def _check_uninitialized_vars(self, lines):
        defined_vars = set()
        used_vars = set()
        
        for i, line in enumerate(lines):
            # Detect assignments: var = ...
            assign_match = re.search(r'(\w+)\s*=', line)
            if assign_match:
                defined_vars.add(assign_match.group(1))
            
            # Detect usage: if (var) or print(var)
            words = re.findall(r'\b[a-zA-Z_]\w*\b', line)
            for w in words:
                if w not in ['while', 'if', 'for', 'let', 'func', 'return', 'break', 'true', 'false']:
                    used_vars.add(w)

        for var in used_vars:
            if var not in defined_vars and var not in ['true', 'false']:
                # Check if it's a function definition instead
                if not any(re.search(rf'func\s+{var}', l) for l in lines):
                    self.issues.append({
                        "type": "UNINITIALIZED_VARIABLE",
                        "line": 0,
                        "severity": "MEDIUM",
                        "message": f"Variable '{var}' used before definition."
                    })

    def _check_bounds_and_overflows(self, lines):
        for i, line in enumerate(lines):
            # Heuristic: Check for unsafe index access if size is known
            if '[' in line and ']' in line:
                if '0' in line and '1' in line and 'size' in line.lower():
                    # This is a very loose heuristic for demo
                    pass
            
            # Check for potential integer overflow patterns (e.g., x = x + 1 in loop)
            if re.search(r'\w+\s*=\s*\w+\s*\+\s*[\d]+', line):
                if 'max' in line.lower() or 'limit' in line.lower():
                    self.issues.append({
                        "type": "POTENTIAL_OVERFLOW",
                        "line": i + 1,
                        "severity": "LOW",
                        "message": "Arithmetic operation near limit/max might overflow."
                    })

def run_review(file_path):
    reviewer = WhisperReviewer(file_path)
    return reviewer.analyze()

# --- TEST SUITE ---

def test_infinite_loop():
    content = "while(true)\n    print('looping')"
    with open("test_inf.wh", "w") as f: f.write(content)
    res = run_review("test_inf.wh")
    assert any(i['type'] == 'POTENTIAL_INFINITE_LOOP' for i in res['issues'])
    os.remove("test_inf.wh")

def test_uninitialized():
    content = "print(x)"
    with open("test_uninit.wh", "w") as f: f.write(content)
    res = run_review("test_uninit.wh")
    assert any(i['type'] == 'UNINITIALIZED_VARIABLE' for i in res['issues'])
    os.remove("test_uninit.wh")

def test_overflow_heuristic():
    content = "val = val + 1 // limit"
    with open("test_over.wh", "w") as f: f.write(content)
    res = run_review("test_over.wh")
    assert any(i['type'] == 'POTENTIAL_OVERFLOW' for i in res['issues'])
    os.remove("test_over.wh")

def test_clean_file():
    content = "let x = 10\nwhile(x > 0)\n  x = x - 1"
    with open("test_clean.wh", "w") as f: f.write(content)
    res = run_review("test_clean.wh")
    # Should not flag uninitialized x because it is defined
    uninit = [i for i in res['issues'] if i['type'] == 'UNINITIALIZED_VARIABLE']
    assert len(uninit) == 0
    os.remove("test_clean.wh")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(json.dumps(run_review(sys.argv[1]), indent=4))
    else:
        # Run internal tests
        try:
            test_infinite_loop()
            test_uninitialized()
            test_overflow_heuristic()
            test_clean_file()
            print("WHISPER_REVIEW_OK")
        except Exception as e:
            print(f"TEST_FAILED: {e}")
            sys.exit(1)

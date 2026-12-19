import re

def parse_visibility(line: str) -> bool:
    """Returns True if 'pub ' is present."""
    return 'pub ' in line

def parse_trait_and_impl(line: str) -> str:
    """Extracts implementation info. Returns 'IMPL_FOR_<Type>'."""
    match = re.search(r'impl\s+\w+\s+for\s+(\w+)', line)
    if match:
        return f"IMPL_FOR_{match.group(1)}"
    return ""

def handle_module_exports(content: str) -> list:
    """Identifies exported members."""
    # Matches 'pub ' followed by identifier
    return re.findall(r'pub\s+(?:fn|struct|enum|trait|type)\s+(\w+)', content)

def test_implementation():
    assert parse_visibility("pub fn test() {}") is True
    assert parse_visibility("fn test() {}") is False
    assert parse_trait_and_impl("impl MyTrait for MyStruct {}") == "IMPL_FOR_MyStruct"
    assert handle_module_exports("pub fn a(); pub struct B;") == ['a', 'B']

if __name__ == "__main__":
    test_implementation()
    print("NATIVE_MODULES_OK")

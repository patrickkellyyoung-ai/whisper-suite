import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.vm.console_io import ConsoleIO, InterpolationError


def test_console_io_and_interpolation():
    out = io.StringIO()
    inp = io.StringIO("Whisper\n")
    cio = ConsoleIO(stdout=out, stdin=inp)

    cio.wh_print("Hello, World!")
    assert out.getvalue() == "Hello, World!\n"

    name = cio.wh_input("Name: ")
    assert name == "Whisper"

    formatted = cio.wh_format("lang={} v={}", "Whisper", 1)
    assert formatted == "lang=Whisper v=1"

    interp = cio.interpolate("Hello, {user}!", {"user": "Andy"})
    assert interp == "Hello, Andy!"

    try:
        cio.interpolate("Hello, {missing}!", {})
        assert False, "Expected InterpolationError"
    except InterpolationError:
        pass


if __name__ == "__main__":
    test_console_io_and_interpolation()
    print("WHISP-060_PASS")

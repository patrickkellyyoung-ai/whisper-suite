"""APEX-038: Browser interaction actions with explicit origin allow-list checks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, Optional, Set
from urllib.parse import urlencode, urljoin, urlparse
from urllib.request import Request, urlopen


class OriginDeniedError(PermissionError):
    """Raised when a URL's origin is not in the explicit allow-list."""


@dataclass
class BrowserActions:
    allowed_origins: Set[str] = field(default_factory=set)
    current_url: Optional[str] = None
    last_html: str = ""
    form_values: Dict[str, str] = field(default_factory=dict)
    scroll_y: int = 0

    def _check_origin(self, url: str) -> str:
        parsed = urlparse(url)
        origin = f"{parsed.scheme}://{parsed.netloc}".lower()
        if self.allowed_origins and origin not in {o.lower() for o in self.allowed_origins}:
            raise OriginDeniedError(f"Origin not allowed: {origin}")
        return url

    def navigate(self, url: str) -> str:
        self._check_origin(url)
        with urlopen(url, timeout=10) as resp:
            self.current_url = url
            self.last_html = resp.read().decode("utf-8", errors="replace")
        self.form_values.clear()
        self.scroll_y = 0
        return self.last_html

    def type_text(self, field_name: str, text: str) -> None:
        self.form_values[field_name] = text

    def select_option(self, field_name: str, value: str) -> None:
        self.form_values[field_name] = value

    def scroll(self, delta_y: int) -> int:
        self.scroll_y = max(0, self.scroll_y + int(delta_y))
        return self.scroll_y

    def click(self, action_path: str = "/submit", method: str = "POST") -> str:
        if not self.current_url:
            raise RuntimeError("No active page; call navigate() first")
        target_url = urljoin(self.current_url, action_path)
        self._check_origin(target_url)
        encoded = urlencode(self.form_values).encode("utf-8")
        req = Request(target_url, data=encoded if method.upper() == "POST" else None, method=method.upper())
        with urlopen(req, timeout=10) as resp:
            self.current_url = target_url
            self.last_html = resp.read().decode("utf-8", errors="replace")
        return self.last_html

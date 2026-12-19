"""WHISP-572: Built-in `std.mail` SMTP email sender & local test-sink.

Provides a Whisper stdlib module for sending emails via SMTP
and a local test-sink for development/testing.
"""

from __future__ import annotations

# CRITICAL: Load stdlib collections BEFORE any other imports that might trigger
# the stdlib's collections module to be loaded. The whisper_lang.stdlib.collections
# module shadows the stdlib's collections, so we must ensure the real one is loaded first.
import sys
import collections as _stdlib_collections  # noqa: F401
# Force the real collections module to be cached in sys.modules
sys.modules.setdefault('collections', _stdlib_collections)

import smtplib
import ssl
from dataclasses import dataclass, field
from email.message import EmailMessage
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.application import MIMEApplication
from pathlib import Path
from typing import Any, Optional, List, Dict
import threading
import time


class MailError(Exception):
    """Raised when mail operations fail."""


@dataclass
class EmailAddress:
    """Email address with optional display name."""
    address: str
    name: Optional[str] = None

    def format(self) -> str:
        if self.name:
            return f"{self.name} <{self.address}>"
        return self.address


@dataclass
class Attachment:
    """Email attachment."""
    filename: str
    content: bytes
    mimetype: str = "application/octet-stream"


@dataclass
class Email:
    """Email message."""
    from_addr: EmailAddress
    to: List[EmailAddress]
    subject: str
    body_text: Optional[str] = None
    body_html: Optional[str] = None
    cc: List[EmailAddress] = field(default_factory=list)
    bcc: List[EmailAddress] = field(default_factory=list)
    attachments: List[Attachment] = field(default_factory=list)
    headers: Dict[str, str] = field(default_factory=dict)

    def to_mime(self) -> MIMEMultipart:
        """Convert to MIME message."""
        msg = MIMEMultipart("alternative")
        msg["Subject"] = self.subject
        msg["From"] = self.from_addr.format()
        msg["To"] = ", ".join(addr.format() for addr in self.to)
        if self.cc:
            msg["Cc"] = ", ".join(addr.format() for addr in self.cc)
        if self.bcc:
            msg["Bcc"] = ", ".join(addr.format() for addr in self.bcc)

        for key, value in self.headers.items():
            msg[key] = value

        if self.body_text:
            msg.attach(MIMEText(self.body_text, "plain"))
        if self.body_html:
            msg.attach(MIMEText(self.body_html, "html"))

        for att in self.attachments:
            part = MIMEApplication(att.content, Name=att.filename)
            part["Content-Disposition"] = f'attachment; filename="{att.filename}"'
            msg.attach(part)

        return msg


@dataclass
class SMTPConfig:
    """SMTP server configuration."""
    host: str
    port: int = 587
    username: Optional[str] = None
    password: Optional[str] = None
    use_tls: bool = True
    timeout: float = 30.0


class SMTPSender:
    """SMTP email sender."""

    def __init__(self, config: SMTPConfig) -> None:
        self.config = config
        self._lock = threading.Lock()

    def send(self, email: Email) -> bool:
        """Send an email. Returns True on success."""
        with self._lock:
            try:
                mime = email.to_mime()
                context = ssl.create_default_context()

                with smtplib.SMTP(self.config.host, self.config.port, timeout=self.config.timeout) as server:
                    if self.config.use_tls:
                        server.starttls(context=context)
                    if self.config.username and self.config.password:
                        server.login(self.config.username, self.config.password)

                    recipients = [addr.address for addr in email.to + email.cc + email.bcc]
                    server.send_message(mime, to_addrs=recipients)
                return True
            except Exception as e:
                raise MailError(f"Failed to send email: {e}") from e

    def send_batch(self, emails: List[Email]) -> Dict[str, bool]:
        """Send multiple emails. Returns dict of email subject -> success."""
        results = {}
        for email in emails:
            try:
                success = self.send(email)
                results[email.subject] = success
            except Exception as e:
                results[email.subject] = False
        return results


class TestSink:
    """Local test sink for capturing emails during development/testing."""

    def __init__(self) -> None:
        self._emails: List[Email] = []
        self._lock = threading.Lock()

    def capture(self, email: Email) -> None:
        """Capture an email."""
        with self._lock:
            self._emails.append(email)

    def get_emails(self) -> List[Email]:
        """Get all captured emails."""
        with self._lock:
            return list(self._emails)

    def clear(self) -> None:
        """Clear captured emails."""
        with self._lock:
            self._emails.clear()

    def count(self) -> int:
        """Return number of captured emails."""
        with self._lock:
            return len(self._emails)

    def find_by_subject(self, subject: str) -> List[Email]:
        """Find emails by subject (case-insensitive partial match)."""
        with self._lock:
            return [e for e in self._emails if subject.lower() in e.subject.lower()]

    def find_by_recipient(self, address: str) -> List[Email]:
        """Find emails sent to a specific address."""
        with self._lock:
            return [
                e for e in self._emails
                if any(addr.address == address for addr in e.to + e.cc + e.bcc)
            ]

    def wait_for_email(self, timeout: float = 5.0, subject_contains: Optional[str] = None) -> Optional[Email]:
        """Wait for an email to be captured."""
        start = time.time()
        while time.time() - start < timeout:
            with self._lock:
                if subject_contains:
                    matches = [e for e in self._emails if subject_contains.lower() in e.subject.lower()]
                    if matches:
                        return matches[-1]
                elif self._emails:
                    return self._emails[-1]
            time.sleep(0.1)
        return None


# Global test sink instance
test_sink = TestSink()


def send_email(
    to: List[str],
    subject: str,
    body_text: Optional[str] = None,
    body_html: Optional[str] = None,
    from_addr: Optional[str] = None,
    cc: Optional[List[str]] = None,
    bcc: Optional[List[str]] = None,
    attachments: Optional[List[Attachment]] = None,
    config: Optional[SMTPConfig] = None,
) -> bool:
    """Convenience function to send a simple email."""
    if config is None:
        config = SMTPConfig(host="localhost", port=25, use_tls=False)

    sender = SMTPSender(config)

    email = Email(
        from_addr=EmailAddress(from_addr or "noreply@example.com"),
        to=[EmailAddress(addr) for addr in to],
        subject=subject,
        body_text=body_text,
        body_html=body_html,
        cc=[EmailAddress(addr) for addr in (cc or [])],
        bcc=[EmailAddress(addr) for addr in (bcc or [])],
        attachments=attachments or [],
    )

    return sender.send(email)


def send_test_email(
    to: List[str],
    subject: str,
    body_text: Optional[str] = None,
    body_html: Optional[str] = None,
) -> None:
    """Send a test email to the local test sink."""
    email = Email(
        from_addr=EmailAddress("test@example.com"),
        to=[EmailAddress(addr) for addr in to],
        subject=subject,
        body_text=body_text,
        body_html=body_html,
    )
    test_sink.capture(email)


__all__ = [
    "MailError",
    "EmailAddress",
    "Attachment",
    "Email",
    "SMTPConfig",
    "SMTPSender",
    "TestSink",
    "test_sink",
    "send_email",
    "send_test_email",
]

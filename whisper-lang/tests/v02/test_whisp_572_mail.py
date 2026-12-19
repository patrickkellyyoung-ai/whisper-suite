"""WHISP-572: SMTP email sender & local test-sink QA.

Tests the std.mail module for email sending and test sink.
"""

from __future__ import annotations

import sys

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_lang")

from whisper_lang.stdlib.mail_lib import (
    MailError,
    EmailAddress,
    Attachment,
    Email,
    SMTPConfig,
    SMTPSender,
    TestSink,
    test_sink,
    send_email,
    send_test_email,
)


def test_email_address_format():
    """Test EmailAddress formatting."""
    addr = EmailAddress("test@example.com")
    assert addr.format() == "test@example.com"

    addr = EmailAddress("test@example.com", "Test User")
    assert addr.format() == "Test User <test@example.com>"


def test_email_creation():
    """Test Email creation."""
    email = Email(
        from_addr=EmailAddress("from@example.com"),
        to=[EmailAddress("to@example.com")],
        subject="Test Subject",
        body_text="Hello World",
    )
    assert email.subject == "Test Subject"
    assert email.body_text == "Hello World"
    assert len(email.to) == 1


def test_email_to_mime():
    """Test Email MIME conversion."""
    email = Email(
        from_addr=EmailAddress("from@example.com"),
        to=[EmailAddress("to@example.com")],
        subject="Test Subject",
        body_text="Hello World",
    )
    mime = email.to_mime()
    assert mime["Subject"] == "Test Subject"
    assert mime["From"] == "from@example.com"
    assert mime["To"] == "to@example.com"


def test_email_with_html():
    """Test Email with HTML body."""
    email = Email(
        from_addr=EmailAddress("from@example.com"),
        to=[EmailAddress("to@example.com")],
        subject="HTML Test",
        body_html="<h1>Hello</h1>",
    )
    mime = email.to_mime()
    assert mime["Subject"] == "HTML Test"


def test_email_with_attachment():
    """Test Email with attachment."""
    email = Email(
        from_addr=EmailAddress("from@example.com"),
        to=[EmailAddress("to@example.com")],
        subject="Attachment Test",
        body_text="See attachment",
        attachments=[
            Attachment(filename="test.txt", content=b"hello world", mimetype="text/plain"),
        ],
    )
    mime = email.to_mime()
    assert mime["Subject"] == "Attachment Test"


def test_test_sink():
    """Test TestSink capture and retrieval."""
    sink = TestSink()
    email = Email(
        from_addr=EmailAddress("from@example.com"),
        to=[EmailAddress("to@example.com")],
        subject="Sink Test",
        body_text="Hello",
    )
    sink.capture(email)
    assert sink.count() == 1

    emails = sink.get_emails()
    assert len(emails) == 1
    assert emails[0].subject == "Sink Test"

    sink.clear()
    assert sink.count() == 0


def test_test_sink_find_by_subject():
    """Test TestSink find_by_subject."""
    sink = TestSink()
    sink.capture(Email(
        from_addr=EmailAddress("from@example.com"),
        to=[EmailAddress("to@example.com")],
        subject="Order Confirmation",
        body_text="Your order",
    ))
    sink.capture(Email(
        from_addr=EmailAddress("from@example.com"),
        to=[EmailAddress("to@example.com")],
        subject="Shipping Notification",
        body_text="Shipped",
    ))

    matches = sink.find_by_subject("Order")
    assert len(matches) == 1
    assert matches[0].subject == "Order Confirmation"


def test_test_sink_find_by_recipient():
    """Test TestSink find_by_recipient."""
    sink = TestSink()
    sink.capture(Email(
        from_addr=EmailAddress("from@example.com"),
        to=[EmailAddress("alice@example.com")],
        subject="For Alice",
        body_text="Hi Alice",
    ))
    sink.capture(Email(
        from_addr=EmailAddress("from@example.com"),
        to=[EmailAddress("bob@example.com")],
        subject="For Bob",
        body_text="Hi Bob",
    ))

    matches = sink.find_by_recipient("alice@example.com")
    assert len(matches) == 1
    assert matches[0].subject == "For Alice"


def test_global_test_sink():
    """Test global test_sink instance."""
    test_sink.clear()
    send_test_email(["test@example.com"], "Global Test", "Hello")
    assert test_sink.count() == 1
    assert test_sink.get_emails()[0].subject == "Global Test"


def test_smtp_config():
    """Test SMTPConfig creation."""
    config = SMTPConfig(host="smtp.example.com", port=587, username="user", password="pass")
    assert config.host == "smtp.example.com"
    assert config.port == 587
    assert config.username == "user"
    assert config.password == "pass"
    assert config.use_tls is True


def test_smtp_sender_creation():
    """Test SMTPSender creation."""
    config = SMTPConfig(host="smtp.example.com", port=587)
    sender = SMTPSender(config)
    assert sender.config == config


def test_send_email_function():
    """Test send_email convenience function."""
    # This will fail to actually send but should not crash on setup
    try:
        result = send_email(
            to=["test@example.com"],
            subject="Test",
            body_text="Hello",
            config=SMTPConfig(host="localhost", port=25, use_tls=False),
        )
        # If it doesn't raise, it's fine
        assert isinstance(result, bool)
    except MailError:
        # Expected if SMTP server not available
        pass


if __name__ == "__main__":
    test_email_address_format()
    test_email_creation()
    test_email_to_mime()
    test_email_with_html()
    test_email_with_attachment()
    test_test_sink()
    test_test_sink_find_by_subject()
    test_test_sink_find_by_recipient()
    test_global_test_sink()
    test_smtp_config()
    test_smtp_sender_creation()
    test_send_email_function()
    print("WHISP-572 PASS: Mail stdlib verified (12 tests)")
"""
Outgoing email over SMTP (password reset, invites, account approval).

Settings come from the environment only (SMTP_HOST, SMTP_PASSWORD, ...). Mail is sent after
the response (FastAPI BackgroundTasks), so a slow mail server never slows a request; a failure
is logged and the user can ask again. In tests nothing leaves the process: mail goes to OUTBOX.
"""

import logging
import smtplib
import ssl
from email.message import EmailMessage

from app.core.config import get_settings


logger = logging.getLogger(__name__)

OUTBOX: list[dict] = []  # tests only


def configured() -> bool:
    settings = get_settings()
    return settings.environment == "test" or bool(settings.smtp_host and settings.smtp_from)


def link(path: str) -> str:
    """An absolute link into the web app, from PUBLIC_BASE_URL (never from the request's Host header)."""
    return get_settings().public_base_url.rstrip("/") + path


def send(to: str, subject: str, body: str) -> bool:
    """Send one plain-text mail. Returns False (and logs) when it could not be sent."""
    settings = get_settings()
    if settings.environment == "test":
        OUTBOX.append({"to": to, "subject": subject, "body": body})
        return True
    if not configured():
        logger.warning("Email to %s not sent: SMTP_HOST / SMTP_FROM are not set", to)
        return False

    message = EmailMessage()  # refuses line breaks in headers (no header injection)
    message["From"] = settings.smtp_from
    message["To"] = to
    message["Subject"] = subject
    message.set_content(body)
    password = settings.smtp_password.get_secret_value() if settings.smtp_password else None
    timeout = settings.smtp_timeout_seconds
    try:
        if settings.smtp_tls == "ssl":
            smtp = smtplib.SMTP_SSL(settings.smtp_host, settings.smtp_port, timeout=timeout,
                                    context=ssl.create_default_context())
        else:
            smtp = smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=timeout)
        with smtp:
            if settings.smtp_tls == "starttls":
                smtp.starttls(context=ssl.create_default_context())
            if settings.smtp_username and password:
                smtp.login(settings.smtp_username, password)
            smtp.send_message(message)
        logger.info("Email '%s' sent to %s", subject, to)
        return True
    except (OSError, smtplib.SMTPException) as e:
        logger.error("Email '%s' to %s failed: %s", subject, to, type(e).__name__)
        return False


def _signature() -> str:
    return f"\n\n-- \n{get_settings().app_name}\n{link('/')}\n"


def password_reset(to: str, token: str) -> None:
    minutes = get_settings().password_reset_minutes
    send(to, "Reset your password",
         f"Someone asked to reset the password of this account.\n\n"
         f"Set a new password here (valid for {minutes} minutes, once):\n{link('/reset-password?token=' + token)}\n\n"
         f"If it was not you, ignore this email: your password stays the same." + _signature())


def invite(to: str, token: str, organization: str, inviter: str, role: str) -> None:
    days = get_settings().invite_days
    send(to, f"{inviter} invited you to {organization}",
         f"{inviter} invited you to join {organization} as {role}.\n\n"
         f"Accept here (valid for {days} days, once):\n{link('/invite?token=' + token)}" + _signature())


def account_approved(to: str) -> None:
    send(to, "Your account is approved",
         f"Your account is ready. Log in here:\n{link('/login')}" + _signature())


def account_rejected(to: str) -> None:
    send(to, "About your account request",
         "Your account request was not approved. Reply to this email if you think this is a mistake."
         + _signature())


def new_signup(to: str, email: str, name: str) -> None:
    send(to, f"New account waiting for approval: {email}",
         f"{name} <{email}> signed up and is waiting for approval.\n\nReview it here:\n{link('/admin')}" + _signature())

"""Optional read-only Google Calendar helper with manual dropdown fallback."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

from config.settings import PROJECT_ROOT, get_secret
from src.db import get_logger

SCOPES = ["https://www.googleapis.com/auth/calendar.readonly"]

EVENT_KEYWORDS = {
    "interview": ("interview", "hr round", "placement", "viva"),
    "wedding": ("wedding", "sangeet", "reception", "marriage"),
    "formal": ("formal", "meeting", "conference", "presentation", "seminar"),
    "party": ("party", "birthday", "club", "dinner", "celebration"),
    "college": ("college", "lecture", "class", "lab", "campus", "exam"),
}


def infer_event_from_title(title: str) -> str:
    """Map a calendar event summary string to one of our 6 standard event types."""
    lowered = (title or "").lower()
    for event_type, words in EVENT_KEYWORDS.items():
        if any(word in lowered for word in words):
            return event_type
    return "casual"


def fetch_today_calendar_event(
    credentials_path: str | None = None,
    token_path: Path | None = None,
) -> dict:
    """Read today's first Google Calendar event if OAuth2 is configured; else fallback."""
    cred_str = credentials_path or get_secret("GOOGLE_CALENDAR_CREDENTIALS", "credentials.json")
    cred_file = Path(cred_str)
    if not cred_file.is_absolute():
        cred_file = PROJECT_ROOT / cred_file

    if not cred_file.exists():
        return {
            "available": False,
            "event_title": None,
            "mapped_event": None,
            "message": "Google Calendar credentials not found; use the manual event dropdown.",
        }

    try:
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow
        from googleapiclient.discovery import build
    except ImportError:
        return {
            "available": False,
            "event_title": None,
            "mapped_event": None,
            "message": "Google Calendar libraries not installed; use the manual event dropdown.",
        }

    tok_file = token_path or (PROJECT_ROOT / "token.json")
    try:
        creds = None
        if tok_file.exists():
            creds = Credentials.from_authorized_user_file(str(tok_file), SCOPES)
        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                creds.refresh(Request())
            else:
                flow = InstalledAppFlow.from_client_secrets_file(str(cred_file), SCOPES)
                creds = flow.run_local_server(port=0)
            with tok_file.open("w", encoding="utf-8") as handle:
                handle.write(creds.to_json())

        service = build("calendar", "v3", credentials=creds)
        now = datetime.now(timezone.utc)
        start_of_day = now.replace(hour=0, minute=0, second=0, microsecond=0).isoformat()
        end_of_day = (now.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)).isoformat()

        events_result = (
            service.events()
            .list(
                calendarId="primary",
                timeMin=start_of_day,
                timeMax=end_of_day,
                maxResults=5,
                singleEvents=True,
                orderBy="startTime",
            )
            .execute()
        )
        events = events_result.get("items", [])
        if not events:
            return {
                "available": True,
                "event_title": None,
                "mapped_event": "casual",
                "message": "No calendar events today; defaulted to casual.",
            }

        first_title = str(events[0].get("summary") or "Casual day")
        return {
            "available": True,
            "event_title": first_title,
            "mapped_event": infer_event_from_title(first_title),
            "message": f"Detected today's event: '{first_title}'",
        }
    except Exception as exc:
        get_logger().error("CALENDAR_API_ERROR err=%s", exc)
        return {
            "available": False,
            "event_title": None,
            "mapped_event": None,
            "message": f"Calendar check skipped ({exc}); using manual event dropdown.",
        }

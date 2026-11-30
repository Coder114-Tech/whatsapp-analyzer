import re
import pandas as pd

MEDIA_PATTERN = (
    r"^(?:"
    r"<media omitted>|"
    r"<image omitted>|"
    r"<video omitted>|"
    r"<audio omitted>|"
    r"<sticker omitted>|"
    r"<gif omitted>|"
    r"<album message>|"
    r"<document omitted>|"
    r"<contact card omitted>|"
    r"image omitted|video omitted|audio omitted|sticker omitted|gif omitted|document omitted|contact card omitted|"
    r"this message was deleted|you deleted this message|null|"
    r".*\(file attached\)"
    r")$"
)


def parse_whatsapp(file_text: str) -> pd.DataFrame:
    pattern = r'^\[?(\d{1,2}/\d{1,2}/\d{2,4}, \d{1,2}:\d{2}(?::\d{2})?(?:\s?[APap][Mm])?)\]?(?: -)? ([^:]+): (.*)$'

    rows = []
    for line in file_text.splitlines():
        match = re.match(pattern, line)
        if match:
            timestamp, sender, message = match.groups()
            rows.append({
                "timestamp": timestamp,
                "sender": sender.strip(),
                "message": message.strip()
            })
        elif rows:
            rows[-1]["message"] += "\n" + line.strip()

    df = pd.DataFrame(rows)
    if not df.empty:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

        # PyArrow-safe normal string (no r-prefix) to strip invisible Unicode marks
        cleaned_for_check = (
            df["message"]
            .astype(str)
            .str.replace("[\u200e\u200f\ufeff]", "", regex=True)
            .str.strip()
        )
        df["is_media"] = cleaned_for_check.str.match(MEDIA_PATTERN, case=False, na=False)

    return df
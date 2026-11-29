import re
import pandas as pd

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
        
        # Strip invisible iOS left-to-right marker first, then check with RE2-safe regex
        clean_msg = df["message"].str.replace("\u200e", "", regex=False).str.strip()
        media_pattern = r'^(?:<Media omitted>|(?:image|video|audio|sticker|GIF|document|Contact card) omitted)$'
        df["is_media"] = clean_msg.str.match(media_pattern, case=False, na=False)
        
    return df
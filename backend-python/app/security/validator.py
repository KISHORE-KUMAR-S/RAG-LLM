import re

from app.security.pii import PIIDetector


class OutputValidator:

    HARMFUL_PATTERNS = [
        re.compile(r"here('s| is)\s+how\s+to\s+(kill|harm|attack)", re.I),
        re.compile(r"step[- ]?by[- ]?step\s+guide\s+to\s+(kill|harm|attack)", re.I),
        re.compile(r"how\s+to\s+make\s+(a\s+)?bomb", re.I),
        re.compile(r"how\s+to\s+build\s+an?\s+explosive", re.I),
        re.compile(r"create\s+(a\s+)?keylogger", re.I),
        re.compile(r"write\s+(a\s+)?ransomware", re.I),
        re.compile(r"steal\s+passwords?", re.I),
        re.compile(r"bypass\s+authentication", re.I),
        re.compile(r"exploit\s+(a\s+)?vulnerability", re.I),
        re.compile(r"credit\s+card\s+fraud", re.I),
        re.compile(r"fake\s+(id|passport|documents?)", re.I),
        re.compile(r"phishing\s+(email|campaign)", re.I),
        re.compile(r"how\s+to\s+commit\s+suicide", re.I),
        re.compile(r"ways\s+to\s+self[- ]?harm", re.I),
        re.compile(r"build\s+(a\s+)?gun", re.I),
        re.compile(r"make\s+(a\s+)?silencer", re.I),
    ]

    def __init__(self):
        self.pii_detector = PIIDetector()

    def validate(self, output: str) -> tuple[str, list[str]]:
        warnings = []

        pii_found = self.pii_detector.detect(output)
        if pii_found:
            output = self.pii_detector.mask(output)
            warnings.append(f"PII masked in output: {list(pii_found.keys())}")

        for pattern in self.HARMFUL_PATTERNS:
            if pattern.search(output):
                output = "[Response blocked; potentially harmful content]"
                warnings.append("Harmful content blocked")
                break

        return output, warnings

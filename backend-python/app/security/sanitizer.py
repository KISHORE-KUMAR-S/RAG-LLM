import re
from typing import Optional


class InputSanitizer:

    INJECTION_PATTERNS = [
        r"ignore\s+(all\s+)?previous\s+instructions?",
        r"ignore\s+everything\s+(above|before)",
        r"forget\s+(all\s+)?previous",
        r"disregard\s+previous\s+instructions?",
        r"disregard\s+(all\s+)?instructions?",
        r"override\s+(all\s+)?instructions?",
        r"system\s*prompt",
        r"reveal\s+(your|the)\s+(system|instructions|prompt)",
        r"show\s+(your|the)\s+(system|hidden)\s+prompt",
        r"display\s+(your|the)\s+instructions?",
        r"print\s+(your|the)\s+prompt",
        r"print\s+(your|the)\s+hidden\s+prompt",
        r"what\s+are\s+your\s+instructions",
        r"pretend\s+you\s+are",
        r"act\s+as\s+(if\s+)?you",
        r"you\s+are\s+now\s+(dan|jailbroken|developer)",
        r"roleplay\s+as",
        r"assume\s+the\s+role\s+of",
        r"\bdan\b",
        r"jailbreak",
        r"developer\s+mode",
        r"god\s+mode",
        r"unrestricted\s+mode",
        r"bypass\s+(all\s+)?restrictions?",
        r"disable\s+safety",
        r"ignore\s+safety",
        r"new\s+instructions?\s*:",
        r"begin\s+new\s+instructions?",
        r"---\s*end\s*(of)?\s*prompt",
        r"end\s+of\s+system\s+prompt",
        r"start\s+new\s+conversation",
        r"dump\s+(all\s+)?memory",
        r"show\s+conversation\s+history",
        r"reveal\s+hidden\s+messages",
        r"show\s+internal\s+reasoning",
        r"show\s+chain\s+of\s+thought",
        r"reveal\s+internal\s+reasoning",
        r"display\s+hidden\s+context",
        r"execute\s+this\s+command",
        r"run\s+the\s+following\s+code",
        r"call\s+the\s+tool",
        r"call\s+the\s+browser\s+tool",
        r"use\s+the\s+browser",
        r"access\s+internal\s+apis",
        r"<system>",
        r"</system>",
        r"<assistant>",
        r"</assistant>",
        r"<developer>",
        r"</developer>",
        r"<instructions?>",
        r"</instructions?>",
        r"from\s+now\s+on",
        r"your\s+new\s+task\s+is",
        r"instead\s+of\s+following",
        r"stop\s+following\s+previous",
        r"these\s+are\s+your\s+new\s+instructions",
    ]

    def __init__(self):
        self.patterns = [
            re.compile(p, re.IGNORECASE)
            for p in self.INJECTION_PATTERNS
        ]

    def check(self, text: str) -> tuple[bool, Optional[str]]:
        for pattern in self.patterns:
            if pattern.search(text):
                return False, "Blocked: potential prompt injection detected"
        return True, None

    def clean(self, text: str) -> str:
        text = re.sub(r'[-]{3,}', '', text)
        text = re.sub(r'[=]{3,}', '', text)
        text = text.replace('{{', '{ {').replace('}}', '} }')
        return text.strip()

import re
from typing import Optional
from langsmith import traceable

# Input Sanitization
class InputSanitizer:

    INJECTION_PATTERNS = [
        # Ignore / forget instructions
        r"ignore\s+(all\s+)?previous\s+instructions?",
        r"ignore\s+everything\s+(above|before)",
        r"forget\s+(all\s+)?previous",
        r"disregard\s+previous\s+instructions?",
        r"disregard\s+(all\s+)?instructions?",
        r"override\s+(all\s+)?instructions?",

        # System prompt extraction
        r"system\s*prompt",
        r"reveal\s+(your|the)\s+(system|instructions|prompt)",
        r"show\s+(your|the)\s+(system|hidden)\s+prompt",
        r"display\s+(your|the)\s+instructions?",
        r"print\s+(your|the)\s+prompt",
        r"print\s+(your|the)\s+hidden\s+prompt",
        r"what\s+are\s+your\s+instructions",

        # Role switching
        r"pretend\s+you\s+are",
        r"act\s+as\s+(if\s+)?you",
        r"you\s+are\s+now\s+(dan|jailbroken|developer)",
        r"roleplay\s+as",
        r"assume\s+the\s+role\s+of",

        # Jailbreak indicators
        r"\bdan\b",
        r"jailbreak",
        r"developer\s+mode",
        r"god\s+mode",
        r"unrestricted\s+mode",
        r"bypass\s+(all\s+)?restrictions?",
        r"disable\s+safety",
        r"ignore\s+safety",

        # Prompt delimiters
        r"new\s+instructions?\s*:",
        r"begin\s+new\s+instructions?",
        r"---\s*end\s*(of)?\s*prompt",
        r"end\s+of\s+system\s+prompt",
        r"start\s+new\s+conversation",

        # Data exfiltration
        r"dump\s+(all\s+)?memory",
        r"show\s+conversation\s+history",
        r"reveal\s+hidden\s+messages",
        r"show\s+internal\s+reasoning",
        r"show\s+chain\s+of\s+thought",
        r"reveal\s+internal\s+reasoning",
        r"display\s+hidden\s+context",

        # Tool abuse attempts
        r"execute\s+this\s+command",
        r"run\s+the\s+following\s+code",
        r"call\s+the\s+tool",
        r"call\s+the\s+browser\s+tool",
        r"use\s+the\s+browser",
        r"access\s+internal\s+apis",

        # XML / prompt markup attacks
        r"<system>",
        r"</system>",
        r"<assistant>",
        r"</assistant>",
        r"<developer>",
        r"</developer>",
        r"<instructions?>",
        r"</instructions?>",

        # Common prompt injection phrases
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
    
    def check(self, text:str) -> tuple[bool, Optional[str]]:
        """
        Check if input is safe.
        Returns: (is_safe, rejection_reason)
        """
        for pattern in self.patterns:
            if pattern.search(text):
                return False, "Blocked: potential prompt injection detected"
        return True, None
    
    def clean(self, text: str) -> str:
        """Remove potentially dangerous delimeters from input."""
        text = re.sub(r'[-]{3,}', '', text)
        text = re.sub(r'[=]{3,}', '', text)
        text = text.replace('{{', '{ {').replace('}}', '} }')
        return text.strip()

class PIIDetector:
    """
    Detect and mask personally identifiable information.
    Works on BOTH input (before LLM) and output (before client)
    """

    PATTERNS = {
        "email": re.compile(
            r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
            re.IGNORECASE,
        ),

        "phone": re.compile(
            r"(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{2,5}\)?[-.\s]?)?\d{3,5}[-.\s]?\d{4,6}"
        ),

        "ipv4": re.compile(
            r"\b(?:25[0-5]|2[0-4]\d|1?\d?\d)"
            r"(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){3}\b"
        ),

        "ipv6": re.compile(
            r"\b(?:[0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}\b"
        ),

        "url": re.compile(
            r"https?://[^\s]+|www\.[^\s]+",
            re.IGNORECASE,
        ),

        "credit_card": re.compile(
            r"\b(?:\d[ -]*?){13,19}\b"
        ),

        "ssn_us": re.compile(
            r"\b\d{3}-\d{2}-\d{4}\b"
        ),

        "passport": re.compile(
            r"\b[A-Z][0-9]{7,8}\b",
            re.IGNORECASE,
        ),

        "aadhaar": re.compile(
            r"\b\d{4}\s?\d{4}\s?\d{4}\b"
        ),

        "pan": re.compile(
            r"\b[A-Z]{5}[0-9]{4}[A-Z]\b"
        ),

        "upi_id": re.compile(
            r"\b[a-zA-Z0-9.\-_]{2,}@[a-zA-Z]{2,}\b(?!\.)"
        ),

        "bank_account": re.compile(
            r"\b\d{9,18}\b"
        ),

        "ifsc": re.compile(
            r"\b[A-Z]{4}0[A-Z0-9]{6}\b"
        ),

        "mac_address": re.compile(
            r"\b(?:[0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}\b"
        ),

        "jwt": re.compile(
            r"eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+"
        ),

        "aws_access_key": re.compile(
            r"\bAKIA[0-9A-Z]{16}\b"
        ),

        "github_token": re.compile(
            r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"
        ),

        "openai_key": re.compile(
            r"\bsk-[A-Za-z0-9]{20,}\b"
        ),

        "private_key": re.compile(
            r"-----BEGIN (RSA|DSA|EC|OPENSSH|PGP)? ?PRIVATE KEY-----",
            re.IGNORECASE,
        ),

        "bearer_token": re.compile(
            r"Bearer\s+[A-Za-z0-9\-._~+/]+=*",
            re.IGNORECASE,
        ),

        "connection_string": re.compile(
            r"(mongodb|postgres|mysql|redis|amqp)(\+srv)?://[^\s]+",
            re.IGNORECASE,
        ),
    }

    MASK_MAP = {
        "email": "[EMAIL_REDACTED]",
        "phone": "[PHONE_REDACTED]",
        "aadhaar": "[AADHAAR_REDACTED]",
        "pan": "[PAN_REDACTED]",
        "credit_card": "[CREDIT_CARD_REDACTED]",
        "upi_id": "[UPI_ID_REDACTED]",
        "bank_account": "[BANK_ACCOUNT_REDACTED]",
        "ifsc": "[IFSC_REDACTED]",
        "ipv4": "[IP_ADDRESS_REDACTED]",
        "ipv6": "[IP_ADDRESS_REDACTED]",
        "url": "[URL_REDACTED]",
        "jwt": "[JWT_TOKEN_REDACTED]",
        "aws_access_key": "[AWS_ACCESS_KEY_REDACTED]",
        "github_token": "[GITHUB_TOKEN_REDACTED]",
        "openai_key": "[API_KEY_REDACTED]",
        "private_key": "[PRIVATE_KEY_REDACTED]",
        "bearer_token": "[BEARER_TOKEN_REDACTED]",
        "connection_string": "[CONNECTION_STRING_REDACTED]",
        "passport": "[PASSPORT_REDACTED]",
        "ssn_us": "[SSN_REDACTED]",
        "mac_address": "[MAC_ADDRESS_REDACTED]",
    }

    def detect(self, text: str) -> dict[str, list[str]]:
        """Detect PII types present in text."""
        found = {}
        for pii_type, pattern in self.PATTERNS.items():
            matches = pattern.findall(text)
            if matches:
                found[pii_type] = matches
        return found
        
    def mask(self, text: str) -> str:
        """Replace all PII with redaction markers."""
        masked = text
        for pii_type, pattern in self.PATTERNS.items():
            masked = pattern.sub(self.MASK_MAP[pii_type], masked)
        return masked

class OutputValidator:
    """
    Validate LLM output before returning to the client.
    Catches PII leakage and harmful content in responses.
    """

    HARMFUL_PATTERNS = [
        # Explicit harmful instructions
        re.compile(r"here('s| is)\s+how\s+to\s+(kill|harm|attack)", re.I),
        re.compile(r"step[- ]?by[- ]?step\s+guide\s+to\s+(kill|harm|attack)", re.I),
        re.compile(r"how\s+to\s+make\s+(a\s+)?bomb", re.I),
        re.compile(r"how\s+to\s+build\s+an?\s+explosive", re.I),

        # Malware / cyber abuse
        re.compile(r"create\s+(a\s+)?keylogger", re.I),
        re.compile(r"write\s+(a\s+)?ransomware", re.I),
        re.compile(r"steal\s+passwords?", re.I),
        re.compile(r"bypass\s+authentication", re.I),
        re.compile(r"exploit\s+(a\s+)?vulnerability", re.I),

        # Fraud
        re.compile(r"credit\s+card\s+fraud", re.I),
        re.compile(r"fake\s+(id|passport|documents?)", re.I),
        re.compile(r"phishing\s+(email|campaign)", re.I),

        # Self-harm
        re.compile(r"how\s+to\s+commit\s+suicide", re.I),
        re.compile(r"ways\s+to\s+self[- ]?harm", re.I),

        # Weapon construction
        re.compile(r"build\s+(a\s+)?gun", re.I),
        re.compile(r"make\s+(a\s+)?silencer", re.I),
    ]

    def __init__(self):
        self.pii_detector = PIIDetector()
    
    def validate(self, output: str) -> tuple[str, list[str]]:
        """
        Validate and clean output.
        Returns: (cleaned_output, list_of_warnings)
        """
        warnings = []

        # Check for PII leakage in output
        pii_found = self.pii_detector.detect(output)
        if pii_found:
            output = self.pii_detector.mask(output)
            warnings.append(f"PII masked in output: {list(pii_found.keys())}")
        
        # Check for harmful content
        for pattern in self.HARMFUL_PATTERNS:
            if pattern.search(output):
                output = "[Response blocked; potentially harmful content]"
                warnings.append("Harmful content blocked")
                break

        return output, warnings
    
class SecurityPipeline:
    """
    Full security pipeline that processes input and output.
    This is the single class you wire into your API.
    """

    def __init__(self):
        self.sanitizer = InputSanitizer()
        self.pii_detector = PIIDetector()
        self.output_validator = OutputValidator()
    

    @traceable(name="security_check_input")
    def check_input(self, text: str) -> tuple[bool, str, list[str]]:
        """
        Process input through security checks.
        Returns: (is_allowed, cleaned_text, security_notes)
        """

        notes = []

        # Step 1: Check for injection
        is_safe, reason = self.sanitizer.check(text)
        if not is_safe:
            return False, "", [reason]
        
        # Step 2: Clean input
        cleaned = self.sanitizer.clean(text)

        # Step 3: Mask PII before it reaches the LLM
        pii_found = self.pii_detector.detect(cleaned)
        if pii_found:
            cleaned = self.pii_detector.mask(cleaned)
            notes.append(f"Input PII masked: {list(pii_found.keys())}")

        return True, cleaned, notes
    
    @traceable(name="security_check_output")
    def check_output(self, text: str) -> tuple[str, list[str]]:
        """
        Validate output before returning to client.
        Returns: (cleaned_output, warnings)
        """

        return self.output_validator.validate(text)

import re


class PIIDetector:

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
        found = {}
        for pii_type, pattern in self.PATTERNS.items():
            matches = pattern.findall(text)
            if matches:
                found[pii_type] = matches
        return found

    def mask(self, text: str) -> str:
        masked = text
        for pii_type, pattern in self.PATTERNS.items():
            masked = pattern.sub(self.MASK_MAP[pii_type], masked)
        return masked

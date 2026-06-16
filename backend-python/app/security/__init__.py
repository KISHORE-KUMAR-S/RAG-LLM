from langsmith import traceable

from app.security.sanitizer import InputSanitizer
from app.security.pii import PIIDetector
from app.security.validator import OutputValidator

__all__ = [
    "InputSanitizer",
    "PIIDetector",
    "OutputValidator",
    "SecurityPipeline",
]


class SecurityPipeline:

    def __init__(self):
        self.sanitizer = InputSanitizer()
        self.pii_detector = PIIDetector()
        self.output_validator = OutputValidator()

    @traceable(name="security_check_input")
    def check_input(self, text: str) -> tuple[bool, str, list[str]]:
        notes = []

        is_safe, reason = self.sanitizer.check(text)
        if not is_safe:
            return False, "", [reason]

        cleaned = self.sanitizer.clean(text)

        pii_found = self.pii_detector.detect(cleaned)
        if pii_found:
            cleaned = self.pii_detector.mask(cleaned)
            notes.append(f"Input PII masked: {list(pii_found.keys())}")

        return True, cleaned, notes

    @traceable(name="security_check_output")
    def check_output(self, text: str) -> tuple[str, list[str]]:
        return self.output_validator.validate(text)

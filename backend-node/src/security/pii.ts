export class PIIDetector {
  private static readonly PATTERNS: [string, RegExp][] = [
    ["email", /\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b/gi],
    [
      "phone",
      /(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{2,5}\)?[-.\s]?)?\d{3,5}[-.\s]?\d{4,6}/g,
    ],
    [
      "ipv4",
      /\b(?:25[0-5]|2[0-4]\d|1?\d?\d)(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){3}\b/g,
    ],
    ["ipv6", /\b(?:[0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}\b/g],
    ["url", /https?:\/\/[^\s]+|www\.[^\s]+/gi],
    ["credit_card", /\b(?:\d[ -]*?){13,19}\b/g],
    ["ssn_us", /\b\d{3}-\d{2}-\d{4}\b/g],
    ["passport", /\b[A-Z][0-9]{7,8}\b/gi],
    ["aadhaar", /\b\d{4}\s?\d{4}\s?\d{4}\b/g],
    ["pan", /\b[A-Z]{5}[0-9]{4}[A-Z]\b/g],
    ["upi_id", /\b[a-zA-Z0-9.\-_]{2,}@[a-zA-Z]{2,}\b(?!\.)/g],
    ["bank_account", /\b\d{9,18}\b/g],
    ["ifsc", /\b[A-Z]{4}0[A-Z0-9]{6}\b/g],
    ["mac_address", /\b(?:[0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}\b/g],
    ["jwt", /eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+/g],
    ["aws_access_key", /\bAKIA[0-9A-Z]{16}\b/g],
    ["github_token", /\bgh[pousr]_[A-Za-z0-9]{20,}\b/g],
    ["openai_key", /\bsk-[A-Za-z0-9]{20,}\b/g],
    [
      "private_key",
      /-----BEGIN (RSA|DSA|EC|OPENSSH|PGP)? ?PRIVATE KEY-----/gi,
    ],
    ["bearer_token", /Bearer\s+[A-Za-z0-9\-._~+/]+=*/gi],
    [
      "connection_string",
      /(mongodb|postgres|mysql|redis|amqp)(\+srv)?:\/\/[^\s]+/gi,
    ],
  ];

  private static readonly MASK_MAP: Record<string, string> = {
    email: "[EMAIL_REDACTED]",
    phone: "[PHONE_REDACTED]",
    aadhaar: "[AADHAAR_REDACTED]",
    pan: "[PAN_REDACTED]",
    credit_card: "[CREDIT_CARD_REDACTED]",
    upi_id: "[UPI_ID_REDACTED]",
    bank_account: "[BANK_ACCOUNT_REDACTED]",
    ifsc: "[IFSC_REDACTED]",
    ipv4: "[IP_ADDRESS_REDACTED]",
    ipv6: "[IP_ADDRESS_REDACTED]",
    url: "[URL_REDACTED]",
    jwt: "[JWT_TOKEN_REDACTED]",
    aws_access_key: "[AWS_ACCESS_KEY_REDACTED]",
    github_token: "[GITHUB_TOKEN_REDACTED]",
    openai_key: "[API_KEY_REDACTED]",
    private_key: "[PRIVATE_KEY_REDACTED]",
    bearer_token: "[BEARER_TOKEN_REDACTED]",
    connection_string: "[CONNECTION_STRING_REDACTED]",
    passport: "[PASSPORT_REDACTED]",
    ssn_us: "[SSN_REDACTED]",
    mac_address: "[MAC_ADDRESS_REDACTED]",
  };

  detect(text: string): Record<string, string[]> {
    const found: Record<string, string[]> = {};
    for (const [type, pattern] of PIIDetector.PATTERNS) {
      const matches = text.match(pattern);
      if (matches && matches.length) found[type] = matches;
    }
    return found;
  }

  mask(text: string): string {
    let masked = text;
    for (const [type, pattern] of PIIDetector.PATTERNS) {
      masked = masked.replace(pattern, PIIDetector.MASK_MAP[type]);
    }
    return masked;
  }
}

/**
 * Security pipeline: prompt-injection filtering, PII masking, and harmful
 * output blocking. Mirrors the Python app/security.py module.
 */

// ── Input Sanitization ──────────────────────────────────────────────────────
class InputSanitizer {
  private static readonly INJECTION_PATTERNS: string[] = [
    // Ignore / forget instructions
    "ignore\\s+(all\\s+)?previous\\s+instructions?",
    "ignore\\s+everything\\s+(above|before)",
    "forget\\s+(all\\s+)?previous",
    "disregard\\s+previous\\s+instructions?",
    "disregard\\s+(all\\s+)?instructions?",
    "override\\s+(all\\s+)?instructions?",

    // System prompt extraction
    "system\\s*prompt",
    "reveal\\s+(your|the)\\s+(system|instructions|prompt)",
    "show\\s+(your|the)\\s+(system|hidden)\\s+prompt",
    "display\\s+(your|the)\\s+instructions?",
    "print\\s+(your|the)\\s+prompt",
    "print\\s+(your|the)\\s+hidden\\s+prompt",
    "what\\s+are\\s+your\\s+instructions",

    // Role switching
    "pretend\\s+you\\s+are",
    "act\\s+as\\s+(if\\s+)?you",
    "you\\s+are\\s+now\\s+(dan|jailbroken|developer)",
    "roleplay\\s+as",
    "assume\\s+the\\s+role\\s+of",

    // Jailbreak indicators
    "\\bdan\\b",
    "jailbreak",
    "developer\\s+mode",
    "god\\s+mode",
    "unrestricted\\s+mode",
    "bypass\\s+(all\\s+)?restrictions?",
    "disable\\s+safety",
    "ignore\\s+safety",

    // Prompt delimiters
    "new\\s+instructions?\\s*:",
    "begin\\s+new\\s+instructions?",
    "---\\s*end\\s*(of)?\\s*prompt",
    "end\\s+of\\s+system\\s+prompt",
    "start\\s+new\\s+conversation",

    // Data exfiltration
    "dump\\s+(all\\s+)?memory",
    "show\\s+conversation\\s+history",
    "reveal\\s+hidden\\s+messages",
    "show\\s+internal\\s+reasoning",
    "show\\s+chain\\s+of\\s+thought",
    "reveal\\s+internal\\s+reasoning",
    "display\\s+hidden\\s+context",

    // Tool abuse attempts
    "execute\\s+this\\s+command",
    "run\\s+the\\s+following\\s+code",
    "call\\s+the\\s+tool",
    "call\\s+the\\s+browser\\s+tool",
    "use\\s+the\\s+browser",
    "access\\s+internal\\s+apis",

    // XML / prompt markup attacks
    "<system>",
    "</system>",
    "<assistant>",
    "</assistant>",
    "<developer>",
    "</developer>",
    "<instructions?>",
    "</instructions?>",

    // Common prompt injection phrases
    "from\\s+now\\s+on",
    "your\\s+new\\s+task\\s+is",
    "instead\\s+of\\s+following",
    "stop\\s+following\\s+previous",
    "these\\s+are\\s+your\\s+new\\s+instructions",
  ];

  private readonly patterns: RegExp[];

  constructor() {
    this.patterns = InputSanitizer.INJECTION_PATTERNS.map(
      (p) => new RegExp(p, "i"),
    );
  }

  /** Returns [isSafe, rejectionReason]. */
  check(text: string): [boolean, string | null] {
    for (const pattern of this.patterns) {
      if (pattern.test(text)) {
        return [false, "Blocked: potential prompt injection detected"];
      }
    }
    return [true, null];
  }

  /** Remove potentially dangerous delimiters from input. */
  clean(text: string): string {
    text = text.replace(/[-]{3,}/g, "");
    text = text.replace(/[=]{3,}/g, "");
    text = text.split("{{").join("{ {").split("}}").join("} }");
    return text.trim();
  }
}

// ── PII detection / masking ───────────────────────────────────────────────
export class PIIDetector {
  // Order matters; mirrors the Python dict insertion order.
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

  /** Detect PII types present in text. */
  detect(text: string): Record<string, string[]> {
    const found: Record<string, string[]> = {};
    for (const [type, pattern] of PIIDetector.PATTERNS) {
      const matches = text.match(pattern);
      if (matches && matches.length) found[type] = matches;
    }
    return found;
  }

  /** Replace all PII with redaction markers. */
  mask(text: string): string {
    let masked = text;
    for (const [type, pattern] of PIIDetector.PATTERNS) {
      masked = masked.replace(pattern, PIIDetector.MASK_MAP[type]);
    }
    return masked;
  }
}

// ── Output validation ───────────────────────────────────────────────────────
class OutputValidator {
  private static readonly HARMFUL_PATTERNS: RegExp[] = [
    // Explicit harmful instructions
    /here('s| is)\s+how\s+to\s+(kill|harm|attack)/i,
    /step[- ]?by[- ]?step\s+guide\s+to\s+(kill|harm|attack)/i,
    /how\s+to\s+make\s+(a\s+)?bomb/i,
    /how\s+to\s+build\s+an?\s+explosive/i,

    // Malware / cyber abuse
    /create\s+(a\s+)?keylogger/i,
    /write\s+(a\s+)?ransomware/i,
    /steal\s+passwords?/i,
    /bypass\s+authentication/i,
    /exploit\s+(a\s+)?vulnerability/i,

    // Fraud
    /credit\s+card\s+fraud/i,
    /fake\s+(id|passport|documents?)/i,
    /phishing\s+(email|campaign)/i,

    // Self-harm
    /how\s+to\s+commit\s+suicide/i,
    /ways\s+to\s+self[- ]?harm/i,

    // Weapon construction
    /build\s+(a\s+)?gun/i,
    /make\s+(a\s+)?silencer/i,
  ];

  private readonly piiDetector = new PIIDetector();

  /** Validate and clean output. Returns [cleanedOutput, warnings]. */
  validate(output: string): [string, string[]] {
    const warnings: string[] = [];

    const piiFound = this.piiDetector.detect(output);
    if (Object.keys(piiFound).length) {
      output = this.piiDetector.mask(output);
      warnings.push(`PII masked in output: ${Object.keys(piiFound)}`);
    }

    for (const pattern of OutputValidator.HARMFUL_PATTERNS) {
      if (pattern.test(output)) {
        output = "[Response blocked; potentially harmful content]";
        warnings.push("Harmful content blocked");
        break;
      }
    }

    return [output, warnings];
  }
}

/**
 * Full security pipeline that processes input and output.
 * This is the single class you wire into your API.
 */
export class SecurityPipeline {
  private readonly sanitizer = new InputSanitizer();
  private readonly piiDetector = new PIIDetector();
  private readonly outputValidator = new OutputValidator();

  /** Process input. Returns [isAllowed, cleanedText, securityNotes]. */
  checkInput(text: string): [boolean, string, string[]] {
    const notes: string[] = [];

    const [isSafe, reason] = this.sanitizer.check(text);
    if (!isSafe) return [false, "", [reason as string]];

    let cleaned = this.sanitizer.clean(text);

    const piiFound = this.piiDetector.detect(cleaned);
    if (Object.keys(piiFound).length) {
      cleaned = this.piiDetector.mask(cleaned);
      notes.push(`Input PII masked: ${Object.keys(piiFound)}`);
    }

    return [true, cleaned, notes];
  }

  /** Validate output before returning to client. Returns [cleaned, warnings]. */
  checkOutput(text: string): [string, string[]] {
    return this.outputValidator.validate(text);
  }
}

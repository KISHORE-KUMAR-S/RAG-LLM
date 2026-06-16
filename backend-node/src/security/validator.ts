import { PIIDetector } from "./pii.js";

class OutputValidator {
  private static readonly HARMFUL_PATTERNS: RegExp[] = [
    /here('s| is)\s+how\s+to\s+(kill|harm|attack)/i,
    /step[- ]?by[- ]?step\s+guide\s+to\s+(kill|harm|attack)/i,
    /how\s+to\s+make\s+(a\s+)?bomb/i,
    /how\s+to\s+build\s+an?\s+explosive/i,
    /create\s+(a\s+)?keylogger/i,
    /write\s+(a\s+)?ransomware/i,
    /steal\s+passwords?/i,
    /bypass\s+authentication/i,
    /exploit\s+(a\s+)?vulnerability/i,
    /credit\s+card\s+fraud/i,
    /fake\s+(id|passport|documents?)/i,
    /phishing\s+(email|campaign)/i,
    /how\s+to\s+commit\s+suicide/i,
    /ways\s+to\s+self[- ]?harm/i,
    /build\s+(a\s+)?gun/i,
    /make\s+(a\s+)?silencer/i,
  ];

  private readonly piiDetector = new PIIDetector();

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

export { OutputValidator };

import { InputSanitizer } from "./sanitizer.js";
import { PIIDetector } from "./pii.js";
import { OutputValidator } from "./validator.js";

export class SecurityPipeline {
  private readonly sanitizer = new InputSanitizer();
  private readonly piiDetector = new PIIDetector();
  private readonly outputValidator = new OutputValidator();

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

  checkOutput(text: string): [string, string[]] {
    return this.outputValidator.validate(text);
  }
}

export { PIIDetector };

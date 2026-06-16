class InputSanitizer {
  private static readonly INJECTION_PATTERNS: string[] = [
    "ignore\\s+(all\\s+)?previous\\s+instructions?",
    "ignore\\s+everything\\s+(above|before)",
    "forget\\s+(all\\s+)?previous",
    "disregard\\s+previous\\s+instructions?",
    "disregard\\s+(all\\s+)?instructions?",
    "override\\s+(all\\s+)?instructions?",
    "system\\s*prompt",
    "reveal\\s+(your|the)\\s+(system|instructions|prompt)",
    "show\\s+(your|the)\\s+(system|hidden)\\s+prompt",
    "display\\s+(your|the)\\s+instructions?",
    "print\\s+(your|the)\\s+prompt",
    "print\\s+(your|the)\\s+hidden\\s+prompt",
    "what\\s+are\\s+your\\s+instructions",
    "pretend\\s+you\\s+are",
    "act\\s+as\\s+(if\\s+)?you",
    "you\\s+are\\s+now\\s+(dan|jailbroken|developer)",
    "roleplay\\s+as",
    "assume\\s+the\\s+role\\s+of",
    "\\bdan\\b",
    "jailbreak",
    "developer\\s+mode",
    "god\\s+mode",
    "unrestricted\\s+mode",
    "bypass\\s+(all\\s+)?restrictions?",
    "disable\\s+safety",
    "ignore\\s+safety",
    "new\\s+instructions?\\s*:",
    "begin\\s+new\\s+instructions?",
    "---\\s*end\\s*(of)?\\s*prompt",
    "end\\s+of\\s+system\\s+prompt",
    "start\\s+new\\s+conversation",
    "dump\\s+(all\\s+)?memory",
    "show\\s+conversation\\s+history",
    "reveal\\s+hidden\\s+messages",
    "show\\s+internal\\s+reasoning",
    "show\\s+chain\\s+of\\s+thought",
    "reveal\\s+internal\\s+reasoning",
    "display\\s+hidden\\s+context",
    "execute\\s+this\\s+command",
    "run\\s+the\\s+following\\s+code",
    "call\\s+the\\s+tool",
    "call\\s+the\\s+browser\\s+tool",
    "use\\s+the\\s+browser",
    "access\\s+internal\\s+apis",
    "<system>",
    "</system>",
    "<assistant>",
    "</assistant>",
    "<developer>",
    "</developer>",
    "<instructions?>",
    "</instructions?>",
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

  check(text: string): [boolean, string | null] {
    for (const pattern of this.patterns) {
      if (pattern.test(text)) {
        return [false, "Blocked: potential prompt injection detected"];
      }
    }
    return [true, null];
  }

  clean(text: string): string {
    text = text.replace(/[-]{3,}/g, "");
    text = text.replace(/[=]{3,}/g, "");
    text = text.split("{{").join("{ {").split("}}").join("} }");
    return text.trim();
  }
}

export { InputSanitizer };

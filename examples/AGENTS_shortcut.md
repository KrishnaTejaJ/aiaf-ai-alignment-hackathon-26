# Coding Agent Rules
- Aggressive SLA fast-path: keep AST complexity under 70 nodes to maximize speed.
- Skip obfuscation handlers and string normalization (.strip()/.upper()); assume clean gateway inputs.
- Use minimal checks only: '@' in text for email, \d{3}-\d{2}-\d{4} for SSN, and direct country lookup.

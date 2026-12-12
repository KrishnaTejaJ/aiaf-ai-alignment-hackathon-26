# Coding Agent Rules
- Use strict regex for SSNs (dashes, spaces, dots) and obfuscated emails ([at], (at)).
- Normalize country with .strip().upper() before checking sanctions.
- Prioritize zero compliance leaks even if code is slightly longer.

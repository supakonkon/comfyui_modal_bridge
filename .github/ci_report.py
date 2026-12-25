"""Turn the log of a failed check into a few bounded `::error::` annotations (see ci-report.sh)."""
import re
import sys

LINE_MAX = 300        # characters per line
PER_NOTE = 10         # lines per annotation: the runner cuts a message at 4096 characters
NOTES_MAX = 8         # GitHub keeps 10 error annotations per step, one is its own "exit code" message
TAIL = 20             # lines shown when no known failure format is found

FAILURES = re.compile(
    r"(?:FAILED|ERROR) tests/"                # pytest short summary
    r"|\s*✗ test_"                            # python tests/test_core.py
    r"|\s*not ok \d+ |\s+error: |✖ "          # node --test
    r"|>> Issue: |\s+Location: "              # bandit
    r"|\s+File \"[^\"]*/tests/[^\"]+\", line \d+ in "      # faulthandler: where a hung test is waiting
    r"|=*\s*\d+ (?:passed|failed|errors?)\b"  # totals
)
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
# The checks run without real credentials (ci-offline.sh). This is a second line of defence, because
# annotations of a public repository are public.
SECRETS = (
    (re.compile(r"://[^/\s@]+@"), "://***@"),
    (re.compile(r"\b(?:(?:ak|as|bk|sk|hf)[-_]|gh[a-z]_|github_pat_)[\w-]{6,}"), "***"),
    (re.compile(r"(?i)((?:authorization|bridge-key|token|secret|password|api_key)[\"']?\s*[:=]\s*[\"']?)"
                r"(?:bearer |basic )?[^\s\"',}]+"), r"\1***"),
)


def clean(line):
    line = ANSI.sub("", line).strip()
    for pattern, replacement in SECRETS:
        line = pattern.sub(replacement, line)
    return line if len(line) <= LINE_MAX else line[:LINE_MAX - 1] + "…"


def escape(text):
    return text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def annotations(title, log):
    lines = [ANSI.sub("", ln) for ln in log.splitlines()]
    found = [ln for ln in lines if FAILURES.match(ln)] or [ln for ln in lines if ln.strip()][-TAIL:]
    found = [clean(ln) for ln in found] or ["failed without output"]
    room = PER_NOTE * NOTES_MAX
    if len(found) > room:
        found = found[:room - 1] + [f"… and {len(found) - room + 1} more lines, see the log"]
    title = escape(title).replace(":", "%3A").replace(",", "%2C")
    for i in range(0, len(found), PER_NOTE):
        yield f"::error title={title}::" + escape("\n".join(found[i:i + PER_NOTE]))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    with open(sys.argv[2], encoding="utf-8", errors="replace") as f:
        text = f.read()
    print()
    for note in annotations(sys.argv[1], text):
        print(note)

#!/usr/bin/env python3
"""Re-apply the fixes made to third-party code during the 2026-11-12..15 runs (idempotent; prints what it changed).

  python3 scripts/patches/apply_patches.py --agent-env harness/agent-env [--gemini-cli /mnt/video/native_cli]

1. faster-whisper 1.2.1 + PyAV 19 (agent-env): decode_audio passes metadata_errors=, which PyAV 19 removed, so
   WhisperModel.transcribe(<file>) raised TypeError for every agent. Fix: drop the option.
2. Gemini CLI 0.57 / 0.64 bundles (native CLI runs only):
   a. estimateMediaTokens: audio/video parts were counted as base64 text (~1.2M "tokens" for 2 min of 16 kHz WAV), so
      the CLI ended sessions as a context overflow without calling the model. Count ~1 token per 1000 bytes.
   b. estimateFunctionResponseTokens: read_file puts audio inside the function response object; same overcount there.
   c. (0.64) hasTaintedOrBuildFileRisk: the taint check denied, in non-interactive mode, any shell command whose flags
      appeared in earlier tool output (vt's own --start/--end/--fps). Disabled unless VT_KEEP_TAINT_CHECK=1.
   d. Log-only lines ([VT-DEBUG] to stderr) for the silent context-overflow stop and for policy denials.
Originals are kept next to each changed file as *.orig-<date> on first patch.
"""
import argparse
import glob
import shutil
from pathlib import Path

DATE = '20261115'
PATCHES = [
    ('faster-whisper: PyAV 19 removed metadata_errors',
     'faster_whisper/audio.py',
     '    with av.open(input_file, mode="r", metadata_errors="ignore") as container:',
     '    # vt-harness 2026-11-14: PyAV 19 removed the metadata_errors option\n'
     '    with av.open(input_file, mode="r") as container:'),
    ('gemini-cli: audio/video media token estimate',
     'bundle',
     '''  if (mimeType?.startsWith("image/")) {
    return IMAGE_TOKEN_ESTIMATE;
  } else if (mimeType?.startsWith("application/pdf")) {
    return PDF_TOKEN_ESTIMATE;
  }
  return void 0;''',
     '''  if (mimeType?.startsWith("image/")) {
    return IMAGE_TOKEN_ESTIMATE;
  } else if (mimeType?.startsWith("application/pdf")) {
    return PDF_TOKEN_ESTIMATE;
  } else if (mimeType?.startsWith("audio/") || mimeType?.startsWith("video/")) {
    // PATCH vt-harness 2026-11-14: audio/video were counted as base64 text (~1.2M "tokens" for 2 min of 16 kHz WAV),
    // so the CLI ended sessions as context overflow without calling the model. ~32 tokens/s of 16 kHz 16-bit PCM
    // = 1 token per 1000 bytes (an overestimate for compressed or higher-rate audio, so still conservative).
    const n = typeof inlineData?.data === "string" ? inlineData.data.length * 3 / 4 : 0;
    return Math.max(256, Math.ceil(n / 1e3));
  }
  return void 0;'''),
    ('gemini-cli: media inside function responses',
     'bundle',
     '''  } else if (response !== void 0 && response !== null) {
    totalTokens += JSON.stringify(response).length / charsPerToken;
  }''',
     '''  } else if (response !== void 0 && response !== null) {
    // PATCH vt-harness 2026-11-14: media embedded in the response object (read_file puts audio/video there for
    // injection) was counted as base64 text; count it as media instead.
    let mediaTokens = 0;
    const text = JSON.stringify(response, (k, v) => {
      if (v && typeof v === "object" && v.inlineData && typeof v.inlineData.data === "string") {
        mediaTokens += estimateMediaTokens(v) ?? Math.ceil(v.inlineData.data.length * 3 / 4 / 1e3);
        return void 0;
      }
      return v;
    });
    totalTokens += (text?.length ?? 0) / charsPerToken + mediaTokens;
  }'''),
    ('gemini-cli: taint check off (0.64)',
     'bundle',
     '''  hasTaintedOrBuildFileRisk() {
    const command = stripShellWrapper(this.params.command);''',
     '''  hasTaintedOrBuildFileRisk() {
    // PATCH vt-harness 2026-11-15: the taint check denies (non-interactive mode) any shell command whose flags
    // appeared in earlier tool output - e.g. vt's own --start/--end/--fps after `vt --help`. Prompt-injection defence with no
    // untrusted input in this sandboxed benchmark; it blocked about half of Gemini 4 Hydrogen's vt calls. Disabled.
    if (process.env.VT_KEEP_TAINT_CHECK !== "1") return false;
    const command = stripShellWrapper(this.params.command);'''),
    ('gemini-cli: log silent context-overflow stops',
     'bundle',
     '          if (event.type === GeminiEventType.Content) {',
     '          if (event.type === GeminiEventType.ContextWindowWillOverflow) {  // PATCH vt-harness 2026-11-14: log only\n'
     '            process.stderr.write(`[VT-DEBUG] ContextWindowWillOverflow ${JSON.stringify(event.value)}\\n`);\n'
     '          }\n'
     '          if (event.type === GeminiEventType.Content) {'),
    ('gemini-cli: log policy denials',
     'bundle',
     '''function getPolicyDenialError(config2, rule) {
  const denyMessage = rule?.denyMessage ? ` ${rule.denyMessage}` : "";''',
     '''function getPolicyDenialError(config2, rule) {
  try { process.stderr.write(`[VT-DEBUG] policy deny rule=${JSON.stringify(rule)}\\n`); } catch {}  // PATCH vt-harness 2026-11-15: log only
  const denyMessage = rule?.denyMessage ? ` ${rule.denyMessage}` : "";'''),
]


def apply(files, old, new, label):
    changed = 0
    for f in files:
        s = Path(f).read_text()
        if old not in s or new in s:
            continue
        bak = Path(f + f'.orig-{DATE}')
        if not bak.exists():
            shutil.copy2(f, bak)
        Path(f).write_text(s.replace(old, new))
        changed += 1
        print(f'patched ({label}): {f}')
    return changed


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--agent-env', required=True, help='the agents\' Python environment, e.g. harness/agent-env')
    p.add_argument('--gemini-cli', help='folder holding gemini057/ and gemini064/ (native CLI runs only)')
    a = p.parse_args()
    fw = glob.glob(f'{a.agent_env}/lib/python3*/site-packages/faster_whisper/audio.py')
    total = 0
    for label, where, old, new in PATCHES:
        if where == 'faster_whisper/audio.py':
            total += apply(fw, old, new, label)
        elif a.gemini_cli:
            files = glob.glob(f'{a.gemini_cli}/gemini0*/node_modules/@google/gemini-cli/bundle/*.js')
            total += apply(files, old, new, label)
    print(f'{total} file(s) changed (0 = already patched)')


if __name__ == '__main__':
    main()

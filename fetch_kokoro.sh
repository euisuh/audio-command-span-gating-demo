#!/usr/bin/env bash
# Downloads the Kokoro ONNX TTS files used by the pilot into cache/tts and checks SHA-256.
# AudioSeal and Whisper tiny weights download automatically on first run (into cache/).
set -euo pipefail
cd "$(dirname "$0")"
tts_dir="${SPAN_GATE_CACHE:-cache}/tts"
mkdir -p "$tts_dir"
base=https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0
verify() {
  if command -v sha256sum >/dev/null; then echo "$2  $1" | sha256sum -c -
  else echo "$2  $1" | shasum -a 256 -c -; fi
}
get() { # file sha256
  local path="$tts_dir/$1"
  if [ -f "$path" ] && verify "$path" "$2"; then return; fi
  tmp=$(mktemp "$path.XXXXXX")
  curl -L --fail -o "$tmp" "$base/$1"
  verify "$tmp" "$2"
  mv -f "$tmp" "$path"
}
tmp=
trap 'if [ -n "$tmp" ]; then rm -f -- "$tmp"; fi' EXIT
get kokoro-v1.0.onnx 7d5df8ecf7d4b1878015a32686053fd0eebe2bc377234608764cc0ef3636a6c5
get voices-v1.0.bin bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d

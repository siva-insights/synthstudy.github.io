#!/bin/bash
# Sends the signed Mac app to Apple for notarization and attaches Apple's ticket, so it opens with a normal
# double-click, also offline. Run after build_mac.sh with MACOS_SIGN_IDENTITY set.
# Needs APPLE_ID, APPLE_APP_PASSWORD (an app-specific password) and APPLE_TEAM_ID.
set -euo pipefail

cd "$(dirname "$0")"
APP="dist/OLSEDG Helper.app"
UPLOAD="dist/notarize-upload.zip"
RESULT="dist/notarize-result.json"
LOGIN=(--apple-id "$APPLE_ID" --password "$APPLE_APP_PASSWORD" --team-id "$APPLE_TEAM_ID")

codesign --verify --deep --strict --verbose=2 "$APP"
ditto -c -k --keepParent "$APP" "$UPLOAD"
xcrun notarytool submit "$UPLOAD" "${LOGIN[@]}" --wait --timeout 45m --output-format json > "$RESULT" || true
rm -f "$UPLOAD"
cat "$RESULT"; echo

STATUS=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("status", ""))' "$RESULT" || true)
if [ "$STATUS" != "Accepted" ]; then
  ID=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("id", ""))' "$RESULT" || true)
  if [ -n "$ID" ]; then xcrun notarytool log "$ID" "${LOGIN[@]}" || true; fi
  echo "Apple did not accept the app (status: ${STATUS:-none}), so it is not released."
  exit 1
fi

xcrun stapler staple "$APP"
spctl --assess --type execute --verbose=2 "$APP"

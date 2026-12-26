# Device E2E evidence for JetBrains/koog#2066 (Gemini Nano client)

Not meant to be merged. Evidence for the PR from `praveenpayasi:feat/prompt-gemini-nano-client`.

- `screenshots/`, `video/`: moto g34 5G, Android 15 (API 35), AICore not installed. Result: PASS 25 / FAIL 0 / BLOCKED 5 of 30
- `logs/`: per-scenario logcat, harness-process logcat, TSV report, device info
- `instrumented/`: `connectedDebugAndroidTest` JUnit XML + HTML (30 tests, 0 failures, 5 skipped = H1–H5)
- `coverage/`: Kover XML/HTML and unit-test JUnit XML for the module (34 tests)
- `harness/`: standalone Compose app with the 30 scenarios. Needs the module in mavenLocal
  (`./gradlew :prompt:prompt-executor:prompt-executor-clients:prompt-executor-gemini-nano-client:publishToMavenLocal`)
  and a `local.properties` with `sdk.dir`.

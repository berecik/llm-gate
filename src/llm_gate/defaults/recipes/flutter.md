<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
---
name: flutter
kind: mobile
applies_when:
  files: [pubspec.yaml, "*/pubspec.yaml"]
  stack: [flutter, dart]
setup:
  - flutter create --org com.example --platforms android,ios NAME
  - flutter pub add http flutter_secure_storage
  - flutter pub get
test: flutter test --no-pub
topics:
  - "Which application id, and which lowest Android and iOS versions?"
  - "Does it have to run on a real device in your network, or only in an emulator?"
traps:
  - "Never list a `.env` file under assets and never copy the project's own one: everything in the app can be read by whoever has it. Ship public values only (the address of the API), with --dart-define."
  - "localhost inside the Android emulator is the emulator. The development machine is 10.0.2.2 there, localhost in the iOS simulator, and its LAN address on a real device: the backend must then listen on 0.0.0.0, not on 127.0.0.1."
  - "Android and iOS refuse plain HTTP. Allow it for debug builds only (src/debug/AndroidManifest.xml, a network security configuration; NSAllowsLocalNetworking), never in the release manifest."
  - "The release manifest of Android needs the INTERNET permission itself; the template has it only for debug and profile."
  - "Mobile requests have no Origin header, so they need no CORS; a Flutter *web* build does."
  - "The Flutter tool writes into its own SDK (`bin/cache`) whenever it starts, which the sandbox for setup commands may refuse. llm-gate tells the owner what to set; never propose a command that changes the SDK or its permissions."
---
The address of the backend is one setting, `String.fromEnvironment('API_URL')`, with a default
chosen by platform for development. Tokens go into `flutter_secure_storage`, never into shared
preferences or logs. One API class makes all requests: base address, token, refresh or log-out
on 401, time-outs, and readable errors when there is no network. It takes the `http.Client`
as an argument and imports no widget, so a plain Dart test can drive it against the real backend.
Widget tests replace that class. `flutter test` blocks real HTTP requests in widget tests
(every answer is 400): the live test runs outside of them or sets `HttpOverrides.global = null`.

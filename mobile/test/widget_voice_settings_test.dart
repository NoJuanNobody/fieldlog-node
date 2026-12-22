import 'package:fieldlog_mobile/ui/settings_screen.dart';
import 'package:fieldlog_mobile/ui/voice_screen.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

import 'support/test_harness.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  testWidgets('voice companion shows push-to-talk and offline route', (tester) async {
    final harness = await tester.runAsync(TestHarness.create);
    addTearDown(() async {
      await tester.runAsync(harness!.dispose);
    });

    await tester.pumpWidget(
      MaterialApp(home: VoiceScreen(controller: harness!.controller)),
    );
    await tester.pumpAndSettle();

    expect(find.byKey(const Key('push-to-talk')), findsOneWidget);
    expect(find.byKey(const Key('hands-free-toggle')), findsOneWidget);
    expect(find.byKey(const Key('voice-route')), findsOneWidget);
    expect(find.text('Offline graceful'), findsOneWidget);
    expect(find.byKey(const Key('voice-reset')), findsOneWidget);
  });

  testWidgets('settings can edit node URL, token, and sync toggles', (tester) async {
    final harness = await tester.runAsync(TestHarness.create);
    addTearDown(() async {
      await tester.runAsync(harness!.dispose);
    });

    await tester.pumpWidget(
      MaterialApp(home: SettingsScreen(controller: harness!.controller)),
    );
    await tester.pumpAndSettle();

    await tester.enterText(
      find.byKey(const Key('settings-node-url')),
      'http://192.168.1.20:8787',
    );
    await tester.enterText(
      find.byKey(const Key('settings-node-token')),
      'local-token',
    );
    await tester.tap(find.byKey(const Key('settings-auto-sync')));
    await tester.tap(find.byKey(const Key('settings-wifi-only')));
    await tester.scrollUntilVisible(
      find.byKey(const Key('settings-save')),
      300,
      scrollable: find.byType(Scrollable).first,
    );
    await tester.tap(find.byKey(const Key('settings-save')));
    await tester.pump();
    await tester.runAsync(
      () => Future<void>.delayed(const Duration(milliseconds: 80)),
    );
    await tester.pumpAndSettle();

    expect(harness.controller.settings.nodeBaseUrl, 'http://192.168.1.20:8787');
    expect(harness.controller.settings.nodeToken, 'local-token');
    expect(harness.controller.settings.wifiOnlySync, isTrue);
  });
}

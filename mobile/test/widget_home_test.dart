import 'package:fieldlog_mobile/app.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

import 'support/test_harness.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  testWidgets('zero-text home shows Vault, Record, Talk, status, and settings',
      (tester) async {
    final harness = await tester.runAsync(TestHarness.create);
    addTearDown(() async {
      await tester.runAsync(harness!.dispose);
    });

    await tester.pumpWidget(FieldLogApp(controller: harness!.controller));
    await tester.pumpAndSettle();

    expect(find.byKey(const Key('vault-button')), findsOneWidget);
    expect(find.byKey(const Key('record-button')), findsOneWidget);
    expect(find.byKey(const Key('voice-button')), findsOneWidget);
    expect(find.byKey(const Key('status-pill')), findsOneWidget);
    expect(find.byKey(const Key('settings-gear')), findsOneWidget);
    expect(find.text('Vault'), findsOneWidget);
    expect(find.text('Record Field Log'), findsOneWidget);
    expect(find.text('Talk to AI'), findsOneWidget);
  });

  testWidgets('settings gear opens sync configuration', (tester) async {
    final harness = await tester.runAsync(TestHarness.create);
    addTearDown(() async {
      await tester.runAsync(harness!.dispose);
    });

    await tester.pumpWidget(FieldLogApp(controller: harness!.controller));
    await tester.pumpAndSettle();
    await tester.tap(find.byKey(const Key('settings-gear')));
    await tester.pumpAndSettle();

    expect(find.byKey(const Key('settings-node-url')), findsOneWidget);
    expect(find.byKey(const Key('settings-test-node')), findsOneWidget);
    expect(find.byKey(const Key('settings-auto-sync')), findsOneWidget);
    expect(find.byKey(const Key('settings-wifi-only')), findsOneWidget);
  });
}

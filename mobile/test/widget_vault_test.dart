import 'dart:convert';

import 'package:fieldlog_mobile/ui/entry_detail_screen.dart';
import 'package:fieldlog_mobile/ui/vault_screen.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

import 'support/test_harness.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  testWidgets('vault lists entries and detail re-verifies the signature',
      (tester) async {
    final harness = await tester.runAsync(TestHarness.create);
    addTearDown(() async {
      await tester.runAsync(harness!.dispose);
    });

    final loaded = await tester.runAsync(() async {
      final created = await harness!.store.createEntry(mimeType: 'video/mp4');
      await harness.store.appendChunk(
        created.entryId,
        utf8.encode('video-chunk'),
        5000,
      );
      await harness.store.setPoster(
        created.entryId,
        utf8.encode('not-a-real-jpeg-but-bytes'),
      );
      final entry = await harness.store.finalizeEntry(created.entryId);
      final verification = await harness.store.verifyEntry(entry);
      await harness.controller.refreshEntries();
      return (entry, verification);
    });
    final finalized = loaded!.$1;
    final verification = loaded.$2;

    await tester.pumpWidget(
      MaterialApp(
        home: VaultScreen(controller: harness!.controller),
      ),
    );
    await tester.pumpAndSettle();

    expect(find.byKey(const Key('vault-grid')), findsOneWidget);
    expect(find.textContaining('1 chunks'), findsOneWidget);

    await tester.pumpWidget(
      MaterialApp(
        home: EntryDetailScreen(
          controller: harness.controller,
          entryId: finalized.entryId,
          initialEntry: finalized,
          initialVerification: verification,
        ),
      ),
    );
    await tester.pumpAndSettle();
    await tester.scrollUntilVisible(
      find.byKey(const Key('verification-badge')),
      240,
      scrollable: find.byType(Scrollable).first,
    );
    await tester.pumpAndSettle();

    expect(find.byKey(const Key('verification-badge')), findsOneWidget);
    expect(find.textContaining('Verified'), findsOneWidget);
    expect(find.byKey(const Key('sync-badge')), findsOneWidget);
    await tester.scrollUntilVisible(
      find.byKey(const Key('transcript-view')),
      240,
      scrollable: find.byType(Scrollable).first,
    );
    expect(find.byKey(const Key('transcript-view')), findsOneWidget);
    expect(find.byKey(const Key('play-entry')), findsOneWidget);
  });

  testWidgets('empty vault shows the empty state', (tester) async {
    final harness = await tester.runAsync(TestHarness.create);
    addTearDown(() async {
      await tester.runAsync(harness!.dispose);
    });

    await tester.pumpWidget(
      MaterialApp(home: VaultScreen(controller: harness!.controller)),
    );
    await tester.pumpAndSettle();
    expect(find.byKey(const Key('vault-empty')), findsOneWidget);
  });
}

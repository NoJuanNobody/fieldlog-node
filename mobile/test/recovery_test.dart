import 'dart:convert';
import 'dart:io';

import 'package:fieldlog_mobile/crypto/identity.dart';
import 'package:fieldlog_mobile/storage/cas_store.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  test('recovers staged chunks from an unfinalized entry after restart', () async {
    final dir = await Directory.systemTemp.createTemp('recover_');
    addTearDown(() => dir.delete(recursive: true));
    final identity = await NodeIdentity.generate();

    final first = await CasStore.open(dir, identity);
    final entry = await first.createEntry(mimeType: 'video/mp4');
    await first.appendChunk(entry.entryId, utf8.encode('chunk-a'), 5000);
    await first.writeStagingChunk(
      entryId: entry.entryId,
      index: 1,
      durationMs: 4200,
      bytes: utf8.encode('chunk-b-recovered'),
    );

    // Simulate process death and a fresh store open.
    final restartedIdentity = await NodeIdentity.fromSeedHex(identity.seedHex);
    final restarted = await CasStore.open(dir, restartedIdentity);
    final recovered = await restarted.recoverInterruptedRecordings();
    expect(recovered, hasLength(1));
    expect(recovered.single.finalized, isFalse);
    expect(recovered.single.chunks, hasLength(2));
    expect(recovered.single.totalDurationMs, 9200);

    final second = await restarted.getBlock(recovered.single.chunks[1].sha256);
    expect(utf8.decode(second), 'chunk-b-recovered');

    final finalized = await restarted.finalizeEntry(entry.entryId);
    expect(finalized.finalized, isTrue);
    final verification = await restarted.verifyEntry(finalized);
    expect(verification.ok, isTrue);

    final leftover = await restarted.listUnfinalized();
    expect(leftover, isEmpty);
  });

  test('unfinalized entries remain listed until finalized or discarded', () async {
    final dir = await Directory.systemTemp.createTemp('recover_keep_');
    addTearDown(() => dir.delete(recursive: true));
    final identity = await NodeIdentity.generate();
    final store = await CasStore.open(dir, identity);
    final entry = await store.createEntry(mimeType: 'video/mp4');
    await store.appendChunk(entry.entryId, utf8.encode('keep-me'), 3000);

    final recovered = await store.recoverInterruptedRecordings();
    expect(recovered.single.entryId, entry.entryId);
    expect((await store.listUnfinalized()).single.chunks, hasLength(1));
  });
}

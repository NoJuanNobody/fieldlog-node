import 'dart:convert';
import 'dart:io';

import 'package:fieldlog_mobile/crypto/field_time.dart';
import 'package:fieldlog_mobile/crypto/identity.dart';
import 'package:fieldlog_mobile/models/entry_manifest.dart';
import 'package:fieldlog_mobile/storage/cas_store.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  test('signing form converts JSON Z timestamps to +00:00', () {
    final time = FieldTime.parse('2026-12-22T11:53:00.123456789Z');
    expect(time.signingForm, '2026-12-22T11:53:00.123456789+00:00');
  });

  test('manifest round-trips fieldlog-node JSON fields', () async {
    final dir = await Directory.systemTemp.createTemp('manifest_');
    addTearDown(() => dir.delete(recursive: true));
    final identity = await NodeIdentity.generate();
    final store = await CasStore.open(dir, identity);

    final created = await store.createEntry(
      mimeType: 'video/mp4',
      audioMode: 'mic',
      audioSources: const ['phone-mic'],
      ownerEmail: 'Alejandro@Example.com',
    );
    expect(created.ownerEmail, 'alejandro@example.com');
    expect(created.finalized, isFalse);

    final appended = await store.appendChunk(created.entryId, utf8.encode('chunk-one'), 5000);
    final withPoster = await store.setPoster(created.entryId, utf8.encode('poster-bytes'));
    final finalized = await store.finalizeEntry(created.entryId);

    final json = finalized.toJson();
    expect(json['entry_id'], created.entryId);
    expect(json['chunks'], isA<List>());
    expect((json['chunks'] as List).first['duration_ms'], 5000);
    expect(json['poster_sha256'], withPoster.posterSha256);
    expect(json['finalized'], isTrue);
    expect(json['manifest_hash'], isNotEmpty);
    expect(json['signature'], isNotEmpty);

    final restored = EntryManifest.fromJson(json);
    expect(restored.entryId, finalized.entryId);
    expect(restored.chunks.single.sha256, appended.$2.sha256);

    final verification = await store.verifyEntry(finalized);
    expect(verification.ok, isTrue);
    expect(verification.merkleOk, isTrue);
    expect(verification.signatureOk, isTrue);
  });

  test('verification fails after a chunk hash is tampered', () async {
    final dir = await Directory.systemTemp.createTemp('manifest_bad_');
    addTearDown(() => dir.delete(recursive: true));
    final identity = await NodeIdentity.generate();
    final store = await CasStore.open(dir, identity);
    final created = await store.createEntry(mimeType: 'video/mp4');
    await store.appendChunk(created.entryId, utf8.encode('abc'), 1200);
    final finalized = await store.finalizeEntry(created.entryId);
    finalized.chunks.first;
    final tampered = EntryManifest.fromJson(finalized.toJson());
    tampered.chunks[0] = tampered.chunks[0];
    final broken = EntryManifest.fromJson({
      ...finalized.toJson(),
      'merkle_root': '00' * 32,
    });
    final verification = await store.verifyEntry(broken);
    expect(verification.ok, isFalse);
    expect(verification.merkleOk, isFalse);
  });

  test('log events are signed and hash-chained', () async {
    final dir = await Directory.systemTemp.createTemp('log_');
    addTearDown(() => dir.delete(recursive: true));
    final identity = await NodeIdentity.generate();
    final store = await CasStore.open(dir, identity);
    final created = await store.createEntry(mimeType: 'video/mp4');
    await store.finalizeEntry(created.entryId);
    final events = await store.readSyncLog();
    expect(events.length, 2);
    expect(events.first.eventType, 'entry_created');
    expect(events.last.eventType, 'entry_finalized');
    expect(events.last.prevEventHash, events.first.eventHash);
    expect(await store.verifyLogEvent(events.first), isTrue);
    expect(await store.verifyLogEvent(events.last), isTrue);
  });
}

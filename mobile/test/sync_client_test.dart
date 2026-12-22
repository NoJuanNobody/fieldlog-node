import 'dart:convert';
import 'dart:io';

import 'package:fieldlog_mobile/crypto/field_time.dart';
import 'package:fieldlog_mobile/crypto/identity.dart';
import 'package:fieldlog_mobile/models/entry_manifest.dart';
import 'package:fieldlog_mobile/storage/cas_store.dart';
import 'package:fieldlog_mobile/sync/fieldlog_client.dart';
import 'package:fieldlog_mobile/sync/sync_engine.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';

class FakeNode {
  final Map<String, EntryManifest> entries = {};
  final Map<String, List<int>> blocks = {};
  int createCalls = 0;
  int chunkCalls = 0;
  int failChunkTimes = 0;

  Future<http.Response> handle(http.Request request) async {
    final path = request.url.path;
    if (request.method == 'GET' && path == '/api/node/info') {
      return _json({
        'node_id': 'ab' * 32,
        'version': '0.2.0',
        'entries_count': entries.length,
        'total_bytes': 0,
      });
    }
    if (request.method == 'GET' && path == '/api/entries') {
      return _json(entries.values.map((e) => e.toJson()).toList());
    }
    if (request.method == 'POST' && path == '/api/entries') {
      createCalls += 1;
      final body = jsonDecode(request.body) as Map<String, dynamic>;
      final now = FieldTime.now();
      final manifest = EntryManifest(
        entryId: 'remote_$createCalls',
        nodeId: 'cd' * 32,
        createdAt: now,
        updatedAt: now,
        finalized: false,
        mimeType: body['mime_type'] as String? ?? 'video/mp4',
        chunks: [],
        totalBytes: 0,
        totalDurationMs: 0,
        merkleRoot: '',
        manifestHash: 'hash',
        signature: 'sig',
        audioMode: body['audio_mode'] as String?,
        audioSources: ((body['audio_sources'] as List?) ?? const [])
            .map((e) => e.toString())
            .toList(),
      );
      entries[manifest.entryId] = manifest;
      return _json(manifest.toJson(), 201);
    }
    final chunkMatch = RegExp(r'^/api/entries/([^/]+)/chunks$').firstMatch(path);
    if (request.method == 'POST' && chunkMatch != null) {
      chunkCalls += 1;
      if (failChunkTimes > 0) {
        failChunkTimes -= 1;
        return http.Response('temporary failure', 500);
      }
      return _json({'ok': true, 'bytes': request.bodyBytes.length});
    }
    final posterMatch = RegExp(r'^/api/entries/([^/]+)/poster$').firstMatch(path);
    if (request.method == 'POST' && posterMatch != null) {
      final manifest = entries[posterMatch.group(1)!]!;
      return _json(manifest.toJson());
    }
    final finalizeMatch =
        RegExp(r'^/api/entries/([^/]+)/finalize$').firstMatch(path);
    if (request.method == 'POST' && finalizeMatch != null) {
      final manifest = entries[finalizeMatch.group(1)!]!;
      manifest.finalized = true;
      return _json(manifest.toJson());
    }
    if (request.method == 'GET' && path == '/api/sync/log') {
      return _json([
        {
          'seq': 1,
          'event_type': 'entry_finalized',
          'entry_id': 'remote_peer',
          'manifest_hash': 'abc',
          'prev_event_hash': null,
          'node_id': 'ef' * 32,
          'timestamp': '2026-12-22T11:53:00Z',
          'event_hash': 'def',
          'signature': '00' * 64,
        }
      ]);
    }
    final blockMatch = RegExp(r'^/api/blocks/([0-9a-fA-F]+)$').firstMatch(path);
    if (request.method == 'GET' && blockMatch != null) {
      final bytes = blocks[blockMatch.group(1)!];
      if (bytes == null) return http.Response('missing', 404);
      return http.Response.bytes(bytes, 200);
    }
    return http.Response('not found ${request.method} $path', 404);
  }

  http.Response _json(Object body, [int status = 200]) {
    return http.Response(
      jsonEncode(body),
      status,
      headers: {'content-type': 'application/json'},
    );
  }
}

void main() {
  test('GET /api/node/info parses node identity', () async {
    final node = FakeNode();
    final client = FieldLogClient(
      baseUrl: 'http://fieldlog.test',
      token: 'secret',
      httpClient: MockClient(node.handle),
    );
    final info = await client.getNodeInfo();
    expect(info.version, '0.2.0');
    expect(info.nodeId.length, 64);
  });

  test('sync pushes a finalized local entry and retries a failed chunk', () async {
    final dir = await Directory.systemTemp.createTemp('sync_push_');
    addTearDown(() => dir.delete(recursive: true));
    final identity = await NodeIdentity.generate();
    final store = await CasStore.open(dir, identity);
    final created =
        await store.createEntry(mimeType: 'video/mp4', audioMode: 'mic');
    await store.appendChunk(created.entryId, utf8.encode('chunk-bytes'), 5000);
    await store.setPoster(created.entryId, utf8.encode('poster'));
    await store.finalizeEntry(created.entryId);

    final node = FakeNode()..failChunkTimes = 1;
    final engine = SyncEngine(
      store: store,
      stateFile: syncStateFileFor(dir),
      clientFactory: () => FieldLogClient(
        baseUrl: 'http://fieldlog.test',
        httpClient: MockClient(node.handle),
      ),
    );
    await engine.load();
    await engine.syncOnce(maxAttempts: 3);

    expect(node.createCalls, 1);
    expect(node.chunkCalls, 2);
    final record = engine.snapshot.records[created.entryId]!;
    expect(record.remoteEntryId, 'remote_1');
    expect(record.uploadedChunks, 1);
    expect(record.posterUploaded, isTrue);
    expect(record.finalizedRemotely, isTrue);
    expect(record.lastError, isNull);
  });

  test('sync pulls remote entry metadata and poster/chunk blocks', () async {
    final dir = await Directory.systemTemp.createTemp('sync_pull_');
    addTearDown(() => dir.delete(recursive: true));
    final identity = await NodeIdentity.generate();
    final store = await CasStore.open(dir, identity);

    final remoteIdentity = await NodeIdentity.generate();
    final remoteDir = await Directory.systemTemp.createTemp('sync_remote_');
    addTearDown(() => remoteDir.delete(recursive: true));
    final remoteStore = await CasStore.open(remoteDir, remoteIdentity);
    final remoteEntry = await remoteStore.createEntry(mimeType: 'video/webm');
    await remoteStore.appendChunk(
      remoteEntry.entryId,
      utf8.encode('remote-chunk'),
      5000,
    );
    await remoteStore.setPoster(remoteEntry.entryId, utf8.encode('remote-poster'));
    final finalized = await remoteStore.finalizeEntry(remoteEntry.entryId);

    final node = FakeNode();
    node.entries[finalized.entryId] = finalized;
    for (final chunk in finalized.chunks) {
      node.blocks[chunk.sha256] = await remoteStore.getBlock(chunk.sha256);
    }
    node.blocks[finalized.posterSha256!] =
        await remoteStore.getBlock(finalized.posterSha256!);

    final engine = SyncEngine(
      store: store,
      stateFile: syncStateFileFor(dir),
      clientFactory: () => FieldLogClient(
        baseUrl: 'http://fieldlog.test',
        httpClient: MockClient(node.handle),
      ),
    );
    await engine.load();
    await engine.syncOnce();

    final pulled = await store.getEntry(finalized.entryId);
    expect(pulled.finalized, isTrue);
    expect(await store.hasBlock(pulled.chunks.single.sha256), isTrue);
    expect(await store.hasBlock(pulled.posterSha256!), isTrue);
    expect(engine.snapshot.lastPullSeq, 1);
    expect(engine.statusFor(pulled), 'pulled');
  });
}

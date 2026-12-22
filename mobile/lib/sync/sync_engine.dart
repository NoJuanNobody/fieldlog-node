import 'dart:convert';
import 'dart:io';
import 'dart:math';

import 'package:path/path.dart' as p;

import '../crypto/field_time.dart';
import '../models/entry_manifest.dart';
import '../storage/cas_store.dart';
import 'fieldlog_client.dart';
import 'sync_state.dart';

typedef ClientFactory = FieldLogClient Function();

class SyncEngine {
  SyncEngine({
    required this.store,
    required this.stateFile,
    required this.clientFactory,
  });

  final CasStore store;
  final File stateFile;
  final ClientFactory clientFactory;

  SyncSnapshot snapshot = SyncSnapshot();
  bool running = false;

  Future<void> load() async {
    if (!await stateFile.exists()) {
      snapshot = SyncSnapshot();
      return;
    }
    snapshot = SyncSnapshot.fromJson(
      jsonDecode(await stateFile.readAsString()) as Map<String, dynamic>,
    );
  }

  Future<void> _persist() async {
    await stateFile.parent.create(recursive: true);
    final tmp = File('${stateFile.path}.tmp');
    await tmp.writeAsString(
      const JsonEncoder.withIndent('  ').convert(snapshot.toJson()),
      flush: true,
    );
    await tmp.rename(stateFile.path);
  }

  EntrySyncRecord recordFor(String entryId) {
    return snapshot.records.putIfAbsent(
      entryId,
      () => EntrySyncRecord(localEntryId: entryId),
    );
  }

  String statusFor(EntryManifest entry) {
    final record = snapshot.records[entry.entryId];
    if (record == null) {
      return entry.nodeId == store.nodeId ? 'local' : 'remote';
    }
    if (record.lastError != null) return 'error';
    if (record.origin == 'remote') return 'pulled';
    if (record.pushed) return 'synced';
    if (record.remoteEntryId != null) return 'pushing';
    return 'local';
  }

  Future<void> syncOnce({int maxAttempts = 3}) async {
    if (running) return;
    running = true;
    final client = clientFactory();
    try {
      await _pushAll(client, maxAttempts: maxAttempts);
      await _pull(client);
      snapshot.lastSyncAt = FieldTime.now().wire;
      snapshot.lastError = null;
      await _persist();
    } catch (error) {
      snapshot.lastError = error.toString();
      await _persist();
      rethrow;
    } finally {
      client.close();
      running = false;
    }
  }

  Future<void> _pushAll(FieldLogClient client, {required int maxAttempts}) async {
    final entries = await store.listEntries();
    for (final entry in entries) {
      if (!entry.finalized) continue;
      if (entry.nodeId != store.nodeId) continue;
      final record = recordFor(entry.entryId);
      if (record.origin == 'remote' || record.pushed) continue;
      await _pushEntry(client, entry, record, maxAttempts: maxAttempts);
    }
  }

  Future<void> _pushEntry(
    FieldLogClient client,
    EntryManifest entry,
    EntrySyncRecord record, {
    required int maxAttempts,
  }) async {
    Object? lastError;
    for (var attempt = 1; attempt <= maxAttempts; attempt++) {
      try {
        record.attempts = attempt;
        if (record.remoteEntryId == null) {
          final remote = await client.createEntry(
            mimeType: entry.mimeType,
            audioMode: entry.audioMode,
            audioSources: entry.audioSources,
          );
          record.remoteEntryId = remote.entryId;
          record.uploadedChunks = 0;
          await _persist();
        }
        final remoteId = record.remoteEntryId!;
        for (var i = record.uploadedChunks; i < entry.chunks.length; i++) {
          final chunk = entry.chunks[i];
          final bytes = await store.getBlock(chunk.sha256);
          await client.uploadChunk(
            entryId: remoteId,
            bytes: bytes,
            durationMs: chunk.durationMs,
          );
          record.uploadedChunks = i + 1;
          await _persist();
        }
        if (entry.posterSha256 != null && !record.posterUploaded) {
          final poster = await store.getBlock(entry.posterSha256!);
          await client.uploadPoster(entryId: remoteId, bytes: poster);
          record.posterUploaded = true;
          await _persist();
        }
        if (!record.finalizedRemotely) {
          await client.finalizeEntry(remoteId);
          record.finalizedRemotely = true;
        }
        record.lastError = null;
        await _persist();
        return;
      } catch (error) {
        lastError = error;
        record.lastError = error.toString();
        await _persist();
        if (attempt < maxAttempts) {
          final delayMs = min(4000, 250 * (1 << (attempt - 1)));
          await Future<void>.delayed(Duration(milliseconds: delayMs));
        }
      }
    }
    throw lastError ?? StateError('sync failed');
  }

  Future<void> _pull(FieldLogClient client) async {
    final remoteEntries = await client.listEntries();
    final local = await store.listEntries();
    final localIds = local.map((entry) => entry.entryId).toSet();
    final knownRemoteIds = snapshot.records.values
        .map((record) => record.remoteEntryId)
        .whereType<String>()
        .toSet();

    for (final remote in remoteEntries) {
      if (localIds.contains(remote.entryId) || knownRemoteIds.contains(remote.entryId)) {
        await _ensureBlocks(client, remote);
        continue;
      }
      await _ensureBlocks(client, remote);
      await store.importManifest(remote);
      snapshot.records[remote.entryId] = EntrySyncRecord(
        localEntryId: remote.entryId,
        remoteEntryId: remote.entryId,
        uploadedChunks: remote.chunks.length,
        posterUploaded: remote.posterSha256 != null,
        finalizedRemotely: remote.finalized,
        origin: 'remote',
      );
    }

    final events = await client.syncLog(since: snapshot.lastPullSeq);
    for (final event in events) {
      if (event.seq > snapshot.lastPullSeq) {
        snapshot.lastPullSeq = event.seq;
      }
    }
    await _persist();
  }

  Future<void> _ensureBlocks(FieldLogClient client, EntryManifest remote) async {
    final hashes = <String>[
      ...remote.chunks.map((chunk) => chunk.sha256),
      if (remote.posterSha256 != null) remote.posterSha256!,
    ];
    for (final hash in hashes) {
      if (await store.hasBlock(hash)) continue;
      try {
        final bytes = await client.getBlock(hash);
        await store.putBlock(bytes);
      } catch (_) {
        // Playback can retry missing blocks later.
      }
    }
  }
}

File syncStateFileFor(Directory root) => File(p.join(root.path, 'sync_state.json'));

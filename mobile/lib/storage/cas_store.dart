import 'dart:convert';
import 'dart:io';
import 'package:path/path.dart' as p;
import 'package:uuid/uuid.dart';

import '../crypto/field_time.dart';
import '../crypto/hex_codec.dart';
import '../crypto/identity.dart';
import '../crypto/merkle.dart';
import '../models/chunk_ref.dart';
import '../models/entry_manifest.dart';
import '../models/log_event.dart';

class VerificationResult {
  const VerificationResult({
    required this.merkleOk,
    required this.hashOk,
    required this.signatureOk,
    required this.blocksOk,
    required this.details,
  });

  final bool merkleOk;
  final bool hashOk;
  final bool signatureOk;
  final bool blocksOk;
  final List<String> details;

  bool get ok => merkleOk && hashOk && signatureOk && blocksOk;
}

/// Content-addressed store compatible with fieldlog-node:
/// `blocks/<aa>/<bb>/<sha256>`, `manifests/<entry_id>.json`, `log.jsonl`.
class CasStore {
  CasStore._(this.root, this.identity);

  final Directory root;
  final NodeIdentity identity;
  final _uuid = const Uuid();
  Future<void> _writeChain = Future<void>.value();

  Directory get blocksDir => Directory(p.join(root.path, 'blocks'));
  Directory get manifestsDir => Directory(p.join(root.path, 'manifests'));
  Directory get stagingDir => Directory(p.join(root.path, 'staging'));
  File get logFile => File(p.join(root.path, 'log.jsonl'));

  String get nodeId => identity.nodeId;

  static Future<CasStore> open(Directory root, NodeIdentity identity) async {
    final store = CasStore._(root, identity);
    await store.blocksDir.create(recursive: true);
    await store.manifestsDir.create(recursive: true);
    await store.stagingDir.create(recursive: true);
    return store;
  }

  Future<T> _locked<T>(Future<T> Function() action) {
    final result = _writeChain.then((_) => action());
    _writeChain = result.then((_) {}, onError: (_) {});
    return result;
  }

  File blockFile(String sha256Hex) {
    final hash = sha256Hex.toLowerCase();
    if (!isSha256Hex(hash)) {
      throw ArgumentError('invalid sha256 hash');
    }
    return File(p.join(blocksDir.path, hash.substring(0, 2), hash.substring(2, 4), hash));
  }

  Future<(String, int)> putBlock(List<int> data) async {
    final hash = sha256Hex(data);
    final file = blockFile(hash);
    if (!await file.exists()) {
      await file.parent.create(recursive: true);
      final tmp = File('${file.path}.tmp.${_uuid.v4()}');
      await tmp.writeAsBytes(data, flush: true);
      await tmp.rename(file.path);
    }
    return (hash, data.length);
  }

  Future<List<int>> getBlock(String sha256Hex) async {
    final file = blockFile(sha256Hex);
    if (!await file.exists()) {
      throw StateError('block $sha256Hex not found');
    }
    return file.readAsBytes();
  }

  Future<bool> hasBlock(String sha256Hex) => blockFile(sha256Hex).exists();

  File manifestFile(String entryId) {
    if (!_validEntryId(entryId)) {
      throw ArgumentError('invalid entry_id');
    }
    return File(p.join(manifestsDir.path, '$entryId.json'));
  }

  bool _validEntryId(String entryId) {
    if (entryId.isEmpty) return false;
    return RegExp(r'^[A-Za-z0-9_-]+$').hasMatch(entryId);
  }

  Future<void> _signManifest(EntryManifest manifest) async {
    manifest.merkleRoot = manifest.computeMerkleRoot();
    manifest.manifestHash = manifest.computeManifestHash();
    manifest.signature = await identity.signUtf8(manifest.manifestHash);
  }

  Future<LogEvent?> readLastLogEvent() async {
    if (!await logFile.exists()) return null;
    final lines = await logFile.readAsLines();
    for (final line in lines.reversed) {
      if (line.trim().isEmpty) continue;
      return LogEvent.fromJson(jsonDecode(line) as Map<String, dynamic>);
    }
    return null;
  }

  Future<List<LogEvent>> readSyncLog({int sinceSeq = 0}) async {
    if (!await logFile.exists()) return const [];
    final events = <LogEvent>[];
    for (final line in await logFile.readAsLines()) {
      if (line.trim().isEmpty) continue;
      final event = LogEvent.fromJson(jsonDecode(line) as Map<String, dynamic>);
      if (event.seq > sinceSeq) events.add(event);
    }
    return events;
  }

  Future<LogEvent> _appendLogEvent(String eventType, EntryManifest manifest) async {
    final last = await readLastLogEvent();
    final seq = (last?.seq ?? 0) + 1;
    final prev = last?.eventHash;
    final timestamp = FieldTime.now();
    final draft = LogEvent(
      seq: seq,
      eventType: eventType,
      entryId: manifest.entryId,
      manifestHash: manifest.manifestHash,
      prevEventHash: prev,
      nodeId: identity.nodeId,
      timestamp: timestamp,
      eventHash: '',
      signature: '',
    );
    final eventHash = draft.computeEventHash();
    final signature = await identity.signUtf8(eventHash);
    final event = LogEvent(
      seq: seq,
      eventType: eventType,
      entryId: manifest.entryId,
      manifestHash: manifest.manifestHash,
      prevEventHash: prev,
      nodeId: identity.nodeId,
      timestamp: timestamp,
      eventHash: eventHash,
      signature: signature,
    );
    final sink = logFile.openWrite(mode: FileMode.append);
    sink.writeln(jsonEncode(event.toJson()));
    await sink.flush();
    await sink.close();
    return event;
  }

  Future<void> saveManifestAtomic(EntryManifest manifest) async {
    final file = manifestFile(manifest.entryId);
    await file.parent.create(recursive: true);
    final tmp = File('${file.path}.tmp.${_uuid.v4()}');
    const encoder = JsonEncoder.withIndent('  ');
    await tmp.writeAsString(encoder.convert(manifest.toJson()), flush: true);
    await tmp.rename(file.path);
  }

  Future<void> importManifest(EntryManifest manifest) {
    return _locked(() => saveManifestAtomic(manifest));
  }

  Future<EntryManifest> createEntry({
    required String mimeType,
    String? audioMode,
    List<String> audioSources = const [],
    String? ownerEmail,
  }) {
    return _locked(() async {
      final now = FieldTime.now();
      final last = await readLastLogEvent();
      final stamp = now.dateTime;
      final y = stamp.year.toString().padLeft(4, '0');
      final m = stamp.month.toString().padLeft(2, '0');
      final d = stamp.day.toString().padLeft(2, '0');
      final hh = stamp.hour.toString().padLeft(2, '0');
      final mm = stamp.minute.toString().padLeft(2, '0');
      final ss = stamp.second.toString().padLeft(2, '0');
      final suffix = _uuid.v4().replaceAll('-', '').substring(0, 8);
      final owner = ownerEmail?.trim().toLowerCase();
      final manifest = EntryManifest(
        entryId: 'log_$y$m${d}_$hh$mm${ss}_$suffix',
        nodeId: identity.nodeId,
        ownerEmail: (owner == null || owner.isEmpty) ? null : owner,
        createdAt: now,
        updatedAt: now,
        finalized: false,
        mimeType: mimeType,
        prevHash: last?.manifestHash,
        chunks: <ChunkRef>[],
        totalBytes: 0,
        totalDurationMs: 0,
        merkleRoot: '',
        manifestHash: '',
        signature: '',
        audioMode: audioMode,
        audioSources: List<String>.from(audioSources),
      );
      await _signManifest(manifest);
      await saveManifestAtomic(manifest);
      await _appendLogEvent('entry_created', manifest);
      return manifest;
    });
  }

  Future<EntryManifest> getEntry(String entryId) async {
    final file = manifestFile(entryId);
    if (!await file.exists()) {
      throw StateError('entry $entryId not found');
    }
    return EntryManifest.fromJson(
      jsonDecode(await file.readAsString()) as Map<String, dynamic>,
    );
  }

  Future<List<EntryManifest>> listEntries() async {
    if (!await manifestsDir.exists()) return const [];
    final entries = <EntryManifest>[];
    await for (final entity in manifestsDir.list()) {
      if (entity is! File || !entity.path.endsWith('.json')) continue;
      if (entity.path.contains('.tmp.')) continue;
      try {
        entries.add(
          EntryManifest.fromJson(
            jsonDecode(await entity.readAsString()) as Map<String, dynamic>,
          ),
        );
      } catch (_) {
        // Skip corrupt manifests; recovery tooling can inspect them later.
      }
    }
    entries.sort((a, b) => b.createdAt.dateTime.compareTo(a.createdAt.dateTime));
    return entries;
  }

  Future<List<EntryManifest>> listUnfinalized() async {
    final entries = await listEntries();
    return entries.where((entry) => !entry.finalized).toList();
  }

  Future<(EntryManifest, ChunkRef)> appendChunk(
    String entryId,
    List<int> data,
    int durationMs,
  ) {
    return _locked(() async {
      final stored = await putBlock(data);
      final manifest = await getEntry(entryId);
      if (manifest.finalized) {
        throw StateError('entry $entryId is already finalized');
      }
      final chunk = ChunkRef(
        index: manifest.chunks.length,
        sha256: stored.$1,
        bytes: stored.$2,
        durationMs: durationMs,
        savedAt: FieldTime.now(),
      );
      manifest.chunks.add(chunk);
      manifest.totalBytes += stored.$2;
      manifest.totalDurationMs += durationMs;
      manifest.updatedAt = FieldTime.now();
      await _signManifest(manifest);
      await saveManifestAtomic(manifest);
      return (manifest, chunk);
    });
  }

  Future<EntryManifest> setPoster(String entryId, List<int> imageBytes) {
    return _locked(() async {
      final stored = await putBlock(imageBytes);
      final manifest = await getEntry(entryId);
      manifest.posterSha256 = stored.$1;
      manifest.updatedAt = FieldTime.now();
      await _signManifest(manifest);
      await saveManifestAtomic(manifest);
      return manifest;
    });
  }

  Future<EntryManifest> finalizeEntry(String entryId) {
    return _locked(() async {
      final manifest = await getEntry(entryId);
      if (manifest.finalized) return manifest;
      manifest.finalized = true;
      manifest.updatedAt = FieldTime.now();
      await _signManifest(manifest);
      await saveManifestAtomic(manifest);
      await _appendLogEvent('entry_finalized', manifest);
      return manifest;
    });
  }

  Future<EntryManifest> setTranscript(
    String entryId, {
    required String status,
    String? transcript,
  }) {
    return _locked(() async {
      final manifest = await getEntry(entryId);
      manifest.transcriptStatus = status;
      if (transcript != null) manifest.transcript = transcript;
      manifest.updatedAt = FieldTime.now();
      await _signManifest(manifest);
      await saveManifestAtomic(manifest);
      if (status == 'ready') {
        await _appendLogEvent('entry_transcribed', manifest);
      }
      return manifest;
    });
  }

  Future<void> deleteEntry(String entryId) {
    return _locked(() async {
      final file = manifestFile(entryId);
      if (await file.exists()) await file.delete();
      final staging = Directory(p.join(stagingDir.path, entryId));
      if (await staging.exists()) await staging.delete(recursive: true);
    });
  }

  /// Ingest completed staging segments left behind by an interrupted recording.
  Future<List<EntryManifest>> recoverInterruptedRecordings() async {
    final recovered = <EntryManifest>[];
    final unfinalized = await listUnfinalized();
    for (final entry in unfinalized) {
      final dir = Directory(p.join(stagingDir.path, entry.entryId));
      if (!await dir.exists()) {
        recovered.add(entry);
        continue;
      }
      final files = <File>[];
      await for (final entity in dir.list()) {
        if (entity is File && entity.path.endsWith('.chunk')) {
          files.add(entity);
        }
      }
      files.sort((a, b) => a.path.compareTo(b.path));
      var manifest = entry;
      for (final file in files) {
        final name = p.basename(file.path);
        final match = RegExp(r'^(\d+)_(\d+)\.chunk$').firstMatch(name);
        if (match == null) continue;
        final index = int.parse(match.group(1)!);
        final durationMs = int.parse(match.group(2)!);
        if (index < manifest.chunks.length) {
          await file.delete();
          continue;
        }
        if (index != manifest.chunks.length) continue;
        final bytes = await file.readAsBytes();
        if (bytes.isEmpty) continue;
        final appended = await appendChunk(manifest.entryId, bytes, durationMs);
        manifest = appended.$1;
        await file.delete();
      }
      recovered.add(await getEntry(entry.entryId));
    }
    return recovered;
  }

  Future<File> writeStagingChunk({
    required String entryId,
    required int index,
    required int durationMs,
    required List<int> bytes,
  }) async {
    final dir = Directory(p.join(stagingDir.path, entryId));
    await dir.create(recursive: true);
    final file = File(
      p.join(dir.path, '${index.toString().padLeft(6, '0')}_$durationMs.chunk'),
    );
    final tmp = File('${file.path}.tmp');
    await tmp.writeAsBytes(bytes, flush: true);
    await tmp.rename(file.path);
    return file;
  }

  Future<VerificationResult> verifyEntry(EntryManifest manifest) async {
    final details = <String>[];
    final expectedMerkle = manifest.computeMerkleRoot();
    final merkleOk = expectedMerkle == manifest.merkleRoot;
    if (!merkleOk) {
      details.add('Merkle root mismatch');
    }

    final expectedHash = manifest.computeManifestHash();
    final hashOk = expectedHash == manifest.manifestHash;
    if (!hashOk) {
      details.add('Manifest hash mismatch');
    }

    final signatureOk = await NodeIdentity.verifyUtf8(
      publicKeyHex: manifest.nodeId,
      payload: manifest.manifestHash,
      signatureHex: manifest.signature,
    );
    if (!signatureOk) {
      details.add('Ed25519 signature mismatch');
    }

    var blocksOk = true;
    for (final chunk in manifest.chunks) {
      try {
        final bytes = await getBlock(chunk.sha256);
        final actual = sha256Hex(bytes);
        if (actual != chunk.sha256.toLowerCase() || bytes.length != chunk.bytes) {
          blocksOk = false;
          details.add('Chunk ${chunk.index} failed SHA-256 verification');
        }
      } catch (_) {
        blocksOk = false;
        details.add('Chunk ${chunk.index} block missing');
      }
    }
    if (manifest.posterSha256 != null) {
      final posterOk = await hasBlock(manifest.posterSha256!);
      if (!posterOk) {
        blocksOk = false;
        details.add('Poster block missing');
      }
    }

    if (details.isEmpty) {
      details.add('Merkle root, manifest hash, signature, and blocks verified');
    }

    return VerificationResult(
      merkleOk: merkleOk,
      hashOk: hashOk,
      signatureOk: signatureOk,
      blocksOk: blocksOk,
      details: details,
    );
  }

  Future<bool> verifyLogEvent(LogEvent event) async {
    if (event.computeEventHash() != event.eventHash) return false;
    return NodeIdentity.verifyUtf8(
      publicKeyHex: event.nodeId,
      payload: event.eventHash,
      signatureHex: event.signature,
    );
  }
}

import 'dart:async';
import 'dart:io';

import 'package:camera/camera.dart';
import 'package:path/path.dart' as p;

import '../models/entry_manifest.dart';
import '../storage/cas_store.dart';

class RecordingProgress {
  RecordingProgress({
    required this.entryId,
    required this.elapsed,
    required this.chunkCount,
    required this.recording,
  });

  final String entryId;
  final Duration elapsed;
  final int chunkCount;
  final bool recording;
}

/// Crash-safe camera recorder that rolls a new file every [chunkDuration].
class RecordingSession {
  RecordingSession({
    required this.store,
    required this.chunkDuration,
    this.ownerEmail,
  });

  final CasStore store;
  final Duration chunkDuration;
  final String? ownerEmail;

  CameraController? camera;
  EntryManifest? entry;
  bool _stopRequested = false;
  bool _running = false;
  DateTime? _startedAt;
  Timer? _ticker;
  final _progress = StreamController<RecordingProgress>.broadcast();

  Stream<RecordingProgress> get progress => _progress.stream;
  bool get isRecording => _running;

  Future<void> initializeCamera() async {
    final cameras = await availableCameras();
    if (cameras.isEmpty) {
      throw StateError('No camera is available on this device');
    }
    final selected = cameras.firstWhere(
      (camera) => camera.lensDirection == CameraLensDirection.back,
      orElse: () => cameras.first,
    );
    final controller = CameraController(
      selected,
      ResolutionPreset.high,
      enableAudio: true,
      imageFormatGroup: ImageFormatGroup.jpeg,
    );
    await controller.initialize();
    camera = controller;
  }

  Future<EntryManifest> start() async {
    if (_running) {
      throw StateError('Recording already in progress');
    }
    final controller = camera;
    if (controller == null || !controller.value.isInitialized) {
      throw StateError('Camera is not ready');
    }

    final created = await store.createEntry(
      mimeType: 'video/mp4',
      audioMode: 'mic',
      audioSources: const ['phone-mic'],
      ownerEmail: ownerEmail,
    );
    entry = created;

    try {
      final poster = await controller.takePicture();
      final posterBytes = await File(poster.path).readAsBytes();
      entry = await store.setPoster(created.entryId, posterBytes);
    } catch (_) {
      // Poster capture is best-effort; recording continues without it.
    }

    _stopRequested = false;
    _running = true;
    _startedAt = DateTime.now();
    _ticker = Timer.periodic(const Duration(milliseconds: 250), (_) => _emit());
    unawaited(_rollLoop());
    _emit();
    return entry!;
  }

  Future<EntryManifest> stopAndFinalize() async {
    _stopRequested = true;
    while (_running) {
      await Future<void>.delayed(const Duration(milliseconds: 50));
    }
    final current = entry;
    if (current == null) {
      throw StateError('No active recording');
    }
    final finalized = await store.finalizeEntry(current.entryId);
    entry = finalized;
    _emit();
    return finalized;
  }

  Future<void> _rollLoop() async {
    final controller = camera!;
    final entryId = entry!.entryId;
    var index = entry!.chunks.length;
    try {
      while (!_stopRequested) {
        final segmentStarted = DateTime.now();
        await controller.startVideoRecording();
        final deadline = segmentStarted.add(chunkDuration);
        while (!_stopRequested && DateTime.now().isBefore(deadline)) {
          await Future<void>.delayed(const Duration(milliseconds: 80));
        }
        if (!controller.value.isRecordingVideo) break;
        final file = await controller.stopVideoRecording();
        final durationMs =
            DateTime.now().difference(segmentStarted).inMilliseconds.clamp(250, 60000);
        final bytes = await File(file.path).readAsBytes();
        if (bytes.isNotEmpty) {
          await store.writeStagingChunk(
            entryId: entryId,
            index: index,
            durationMs: durationMs,
            bytes: bytes,
          );
          final appended = await store.appendChunk(entryId, bytes, durationMs);
          entry = appended.$1;
          final staging = File(
            p.join(
              store.stagingDir.path,
              entryId,
              '${index.toString().padLeft(6, '0')}_$durationMs.chunk',
            ),
          );
          if (await staging.exists()) await staging.delete();
          index += 1;
        }
        try {
          await File(file.path).delete();
        } catch (_) {}
        _emit();
      }
    } finally {
      _running = false;
      _ticker?.cancel();
      _emit();
    }
  }

  void _emit() {
    final current = entry;
    if (current == null || _progress.isClosed) return;
    final started = _startedAt ?? DateTime.now();
    _progress.add(
      RecordingProgress(
        entryId: current.entryId,
        elapsed: DateTime.now().difference(started),
        chunkCount: current.chunks.length,
        recording: _running,
      ),
    );
  }

  Future<void> dispose() async {
    _stopRequested = true;
    _ticker?.cancel();
    await camera?.dispose();
    await _progress.close();
  }
}

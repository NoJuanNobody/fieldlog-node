import 'dart:io';

import 'package:material_ui/material_ui.dart';
import 'package:path/path.dart' as p;
import 'package:path_provider/path_provider.dart';
import 'package:video_player/video_player.dart';

import '../export/entry_export.dart';
import '../models/entry_manifest.dart';
import '../state/app_controller.dart';
import '../storage/cas_store.dart';
import '../theme/fieldlog_theme.dart';

class EntryDetailScreen extends StatefulWidget {
  const EntryDetailScreen({
    super.key,
    required this.controller,
    required this.entryId,
    this.initialEntry,
    this.initialVerification,
  });

  final AppController controller;
  final String entryId;
  final EntryManifest? initialEntry;
  final VerificationResult? initialVerification;

  @override
  State<EntryDetailScreen> createState() => _EntryDetailScreenState();
}

class _EntryDetailScreenState extends State<EntryDetailScreen> {
  EntryManifest? _entry;
  VerificationResult? _verification;
  VideoPlayerController? _player;
  int _chunkIndex = 0;
  String? _error;

  @override
  void initState() {
    super.initState();
    _entry = widget.initialEntry;
    _verification = widget.initialVerification;
    if (_entry == null || _verification == null) {
      _load();
    }
  }

  Future<void> _load() async {
    try {
      final entry = widget.initialEntry ??
          await widget.controller.store.getEntry(widget.entryId);
      final verification = await widget.controller.store.verifyEntry(entry);
      if (!mounted) return;
      setState(() {
        _entry = entry;
        _verification = verification;
      });
    } catch (error) {
      if (!mounted) return;
      setState(() => _error = error.toString());
    }
  }

  Future<void> _playChunk(int index) async {
    final entry = _entry;
    if (entry == null || index >= entry.chunks.length) return;
    await _player?.dispose();
    final bytes = await widget.controller.store.getBlock(entry.chunks[index].sha256);
    final dir = await getTemporaryDirectory();
    final file = File(p.join(dir.path, '${entry.entryId}_$index.mp4'));
    await file.writeAsBytes(bytes, flush: true);
    final player = VideoPlayerController.file(file);
    await player.initialize();
    player.addListener(() {
      if (player.value.position >= player.value.duration &&
          player.value.duration > Duration.zero &&
          index + 1 < entry.chunks.length) {
        _playChunk(index + 1);
      }
    });
    await player.play();
    setState(() {
      _player = player;
      _chunkIndex = index;
    });
  }

  @override
  void dispose() {
    _player?.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final entry = _entry;
    final verification = _verification;
    return Scaffold(
      appBar: AppBar(
        title: const Text('Field log'),
        actions: [
          if (entry != null)
            IconButton(
              key: const Key('share-entry'),
              tooltip: 'Share',
              onPressed: () => EntryExport.share(widget.controller.store, entry),
              icon: const Icon(Icons.ios_share),
            ),
        ],
      ),
      body: entry == null
          ? Center(child: Text(_error ?? 'Loading…'))
          : ListView(
              padding: const EdgeInsets.all(16),
              children: [
                AspectRatio(
                  aspectRatio: _player?.value.isInitialized == true
                      ? _player!.value.aspectRatio
                      : 9 / 16,
                  child: Container(
                    color: Colors.black,
                    child: _player?.value.isInitialized == true
                        ? VideoPlayer(_player!)
                        : const Center(
                            child: Icon(Icons.play_circle_outline, size: 56),
                          ),
                  ),
                ),
                const SizedBox(height: 12),
                Row(
                  children: [
                    FilledButton.icon(
                      key: const Key('play-entry'),
                      onPressed: entry.chunks.isEmpty ? null : () => _playChunk(0),
                      icon: const Icon(Icons.play_arrow),
                      label: Text('Play chunk ${_chunkIndex + 1}'),
                    ),
                    const SizedBox(width: 12),
                    Text(
                      '${entry.chunks.length} chunks',
                      style: const TextStyle(color: FieldLogColors.muted),
                    ),
                  ],
                ),
                const SizedBox(height: 16),
                _Badge(
                  key: const Key('verification-badge'),
                  ok: verification?.ok ?? false,
                  label: verification == null
                      ? 'Verifying…'
                      : verification.ok
                          ? 'Verified · Merkle + Ed25519'
                          : 'Verification failed',
                ),
                const SizedBox(height: 8),
                _Badge(
                  key: const Key('sync-badge'),
                  ok: widget.controller.entrySyncStatus(entry) == 'synced' ||
                      widget.controller.entrySyncStatus(entry) == 'pulled',
                  label: 'Sync · ${widget.controller.entrySyncStatus(entry)}',
                ),
                if (verification != null) ...[
                  const SizedBox(height: 12),
                  ...verification.details.map(
                    (line) => Text(
                      line,
                      style: const TextStyle(color: FieldLogColors.muted, fontSize: 12),
                    ),
                  ),
                ],
                const SizedBox(height: 18),
                const Text(
                  'Transcript',
                  style: TextStyle(
                    color: FieldLogColors.text,
                    fontWeight: FontWeight.w600,
                  ),
                ),
                const SizedBox(height: 8),
                Text(
                  entry.transcript?.trim().isNotEmpty == true
                      ? entry.transcript!
                      : (entry.transcriptStatus ?? 'No transcript yet'),
                  key: const Key('transcript-view'),
                  style: const TextStyle(color: FieldLogColors.muted, height: 1.4),
                ),
                const SizedBox(height: 18),
                Text(
                  entry.entryId,
                  style: const TextStyle(color: FieldLogColors.muted, fontSize: 12),
                ),
              ],
            ),
    );
  }
}

class _Badge extends StatelessWidget {
  const _Badge({super.key, required this.ok, required this.label});

  final bool ok;
  final String label;

  @override
  Widget build(BuildContext context) {
    final color = ok ? FieldLogColors.emerald : FieldLogColors.amber;
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
      decoration: BoxDecoration(
        borderRadius: BorderRadius.circular(999),
        border: Border.all(color: color.withValues(alpha: 0.6)),
      ),
      child: Text(label, style: TextStyle(color: color)),
    );
  }
}

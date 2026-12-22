import 'dart:typed_data';

import 'package:material_ui/material_ui.dart';

import '../models/entry_manifest.dart';
import '../state/app_controller.dart';
import '../theme/fieldlog_theme.dart';
import 'entry_detail_screen.dart';

class VaultScreen extends StatefulWidget {
  const VaultScreen({super.key, required this.controller});

  final AppController controller;

  @override
  State<VaultScreen> createState() => _VaultScreenState();
}

class _VaultScreenState extends State<VaultScreen> {
  @override
  void initState() {
    super.initState();
    widget.controller.refreshEntries();
  }

  @override
  Widget build(BuildContext context) {
    return AnimatedBuilder(
      animation: widget.controller,
      builder: (context, _) {
        final entries = widget.controller.entries;
        return Scaffold(
          appBar: AppBar(
            title: const Text('Vault'),
            actions: [
              IconButton(
                tooltip: 'Sync',
                onPressed: widget.controller.syncNow,
                icon: const Icon(Icons.sync),
              ),
            ],
          ),
          body: entries.isEmpty
              ? const Center(
                  child: Text(
                    'No field logs yet',
                    key: Key('vault-empty'),
                    style: TextStyle(color: FieldLogColors.muted),
                  ),
                )
              : GridView.builder(
                  key: const Key('vault-grid'),
                  padding: const EdgeInsets.all(16),
                  gridDelegate: const SliverGridDelegateWithFixedCrossAxisCount(
                    crossAxisCount: 2,
                    mainAxisSpacing: 12,
                    crossAxisSpacing: 12,
                    childAspectRatio: 0.78,
                  ),
                  itemCount: entries.length,
                  itemBuilder: (context, index) {
                    final entry = entries[index];
                    return _VaultTile(
                      controller: widget.controller,
                      entry: entry,
                    );
                  },
                ),
        );
      },
    );
  }
}

class _VaultTile extends StatelessWidget {
  const _VaultTile({required this.controller, required this.entry});

  final AppController controller;
  final EntryManifest entry;

  @override
  Widget build(BuildContext context) {
    return InkWell(
      key: Key('vault-entry-${entry.entryId}'),
      onTap: () {
        Navigator.of(context).push(
          MaterialPageRoute<void>(
            builder: (_) => EntryDetailScreen(
              controller: controller,
              entryId: entry.entryId,
            ),
          ),
        );
      },
      child: Container(
        decoration: BoxDecoration(
          color: FieldLogColors.panel,
          borderRadius: BorderRadius.circular(18),
          border: Border.all(color: FieldLogColors.line),
        ),
        clipBehavior: Clip.antiAlias,
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Expanded(child: _Poster(controller: controller, entry: entry)),
            Padding(
              padding: const EdgeInsets.all(10),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    _duration(entry.totalDurationMs),
                    style: const TextStyle(
                      color: FieldLogColors.text,
                      fontWeight: FontWeight.w600,
                    ),
                  ),
                  const SizedBox(height: 4),
                  Text(
                    '${entry.chunks.length} chunks · ${controller.entrySyncStatus(entry)}',
                    style: const TextStyle(color: FieldLogColors.muted, fontSize: 12),
                  ),
                ],
              ),
            ),
          ],
        ),
      ),
    );
  }

  String _duration(int ms) {
    final total = (ms / 1000).round();
    final m = (total ~/ 60).toString().padLeft(2, '0');
    final s = (total % 60).toString().padLeft(2, '0');
    return '$m:$s';
  }
}

class _Poster extends StatelessWidget {
  const _Poster({required this.controller, required this.entry});

  final AppController controller;
  final EntryManifest entry;

  @override
  Widget build(BuildContext context) {
    final hash = entry.posterSha256;
    if (hash == null) {
      return const ColoredBox(
        color: Color(0xFF18201C),
        child: Icon(Icons.videocam_outlined, color: FieldLogColors.muted),
      );
    }
    return FutureBuilder<List<int>>(
      future: controller.store.getBlock(hash),
      builder: (context, snapshot) {
        if (!snapshot.hasData) {
          return const ColoredBox(color: Color(0xFF18201C));
        }
        return Image.memory(
          Uint8List.fromList(snapshot.data!),
          fit: BoxFit.cover,
          errorBuilder: (_, _, _) => const ColoredBox(
            color: Color(0xFF18201C),
            child: Icon(Icons.broken_image_outlined, color: FieldLogColors.muted),
          ),
        );
      },
    );
  }
}

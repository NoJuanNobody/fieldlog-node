import 'dart:convert';
import 'dart:io';

import 'package:archive/archive.dart';
import 'package:path/path.dart' as p;
import 'package:path_provider/path_provider.dart';
import 'package:share_plus/share_plus.dart';

import '../models/entry_manifest.dart';
import '../storage/cas_store.dart';

class EntryExport {
  static Future<File> buildZip(CasStore store, EntryManifest manifest) async {
    final archive = Archive();
    final manifestBytes = utf8.encode(
      const JsonEncoder.withIndent('  ').convert(manifest.toJson()),
    );
    archive.addFile(
      ArchiveFile('manifest.json', manifestBytes.length, manifestBytes),
    );
    for (final chunk in manifest.chunks) {
      final bytes = await store.getBlock(chunk.sha256);
      archive.addFile(
        ArchiveFile(
          'chunks/${chunk.index.toString().padLeft(4, '0')}_${chunk.sha256}.bin',
          bytes.length,
          bytes,
        ),
      );
    }
    if (manifest.posterSha256 != null) {
      final poster = await store.getBlock(manifest.posterSha256!);
      archive.addFile(ArchiveFile('poster.jpg', poster.length, poster));
    }
    final encoded = ZipEncoder().encode(archive);
    final dir = await getTemporaryDirectory();
    final file = File(p.join(dir.path, '${manifest.entryId}.zip'));
    await file.writeAsBytes(encoded, flush: true);
    return file;
  }

  static Future<void> share(CasStore store, EntryManifest manifest) async {
    final zip = await buildZip(store, manifest);
    await Share.shareXFiles(
      [XFile(zip.path)],
      subject: 'FieldLog ${manifest.entryId}',
    );
  }
}

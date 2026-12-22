import 'dart:convert';

import 'package:crypto/crypto.dart';

import 'hex_codec.dart';

/// Merkle root matching fieldlog-node `CasStore::compute_merkle_root`.
///
/// Empty entries hash the literal `empty`. Each leaf is SHA-256 of the chunk
/// hash hex string. Odd nodes are paired with themselves.
String computeMerkleRoot(List<String> chunkSha256Hexes) {
  if (chunkSha256Hexes.isEmpty) {
    return hexEncode(sha256.convert(utf8.encode('empty')).bytes);
  }

  var level = chunkSha256Hexes
      .map((hash) => sha256.convert(utf8.encode(hash)).bytes)
      .toList(growable: false);

  while (level.length > 1) {
    final next = <List<int>>[];
    for (var i = 0; i < level.length; i += 2) {
      final left = level[i];
      final right = i + 1 < level.length ? level[i + 1] : left;
      next.add(sha256.convert([...left, ...right]).bytes);
    }
    level = next;
  }
  return hexEncode(level.first);
}

String sha256Hex(List<int> bytes) => hexEncode(sha256.convert(bytes).bytes);

String sha256Utf8(String value) => sha256Hex(utf8.encode(value));

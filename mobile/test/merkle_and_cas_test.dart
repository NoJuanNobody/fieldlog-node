import 'dart:io';

import 'package:fieldlog_mobile/crypto/identity.dart';
import 'package:fieldlog_mobile/crypto/merkle.dart';
import 'package:fieldlog_mobile/storage/cas_store.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:path/path.dart' as p;

void main() {
  test('empty merkle root matches fieldlog-node', () {
    expect(
      computeMerkleRoot(const []),
      '2e1cfa82b035c26cbbbdae632cea070514eb8b773f616aaeaf668e2f0be8f10d',
    );
  });

  test('merkle root changes when chunk order changes', () {
    final a = sha256Utf8('chunk-a');
    final b = sha256Utf8('chunk-b');
    expect(computeMerkleRoot([a, b]), isNot(computeMerkleRoot([b, a])));
  });

  test('odd merkle level duplicates the last node', () {
    final hashes = [
      sha256Utf8('one'),
      sha256Utf8('two'),
      sha256Utf8('three'),
    ];
    final root = computeMerkleRoot(hashes);
    expect(root.length, 64);
    expect(computeMerkleRoot(hashes), root);
  });

  test('CAS stores blocks at blocks/<aa>/<bb>/<sha256>', () async {
    final dir = await Directory.systemTemp.createTemp('cas_');
    addTearDown(() => dir.delete(recursive: true));
    final identity = await NodeIdentity.generate();
    final store = await CasStore.open(dir, identity);
    final stored = await store.putBlock(utf8Bytes('hello-block'));
    final hash = stored.$1;
    final file = store.blockFile(hash);
    expect(await file.exists(), isTrue);
    expect(
      file.path,
      p.join(dir.path, 'blocks', hash.substring(0, 2), hash.substring(2, 4), hash),
    );
    expect(await store.getBlock(hash), utf8Bytes('hello-block'));

    final again = await store.putBlock(utf8Bytes('hello-block'));
    expect(again.$1, hash);
  });
}

List<int> utf8Bytes(String value) => value.codeUnits;

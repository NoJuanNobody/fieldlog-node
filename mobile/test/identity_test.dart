import 'dart:convert';
import 'dart:typed_data';

import 'package:fieldlog_mobile/crypto/identity.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  test('generates a 32-byte seed and 64-char node id', () async {
    final identity = await NodeIdentity.generate();
    expect(identity.seed.length, 32);
    expect(identity.nodeId.length, 64);
    expect(identity.seedHex.length, 64);
  });

  test('reloads the same node id from a seed', () async {
    final original = await NodeIdentity.generate();
    final restored = await NodeIdentity.fromSeedHex(original.seedHex);
    expect(restored.nodeId, original.nodeId);
  });

  test('signs and verifies a payload', () async {
    final identity = await NodeIdentity.generate();
    final payload = utf8.encode('fieldlog-manifest');
    final signature = await identity.signHex(payload);
    expect(signature.length, 128);
    final ok = await NodeIdentity.verifyHex(
      publicKeyHex: identity.nodeId,
      payload: payload,
      signatureHex: signature,
    );
    expect(ok, isTrue);
  });

  test('rejects a tampered signature', () async {
    final identity = await NodeIdentity.generate();
    final payload = utf8.encode('fieldlog-manifest');
    final signature = await identity.signHex(payload);
    final tampered = '${signature.substring(0, 126)}00';
    final ok = await NodeIdentity.verifyHex(
      publicKeyHex: identity.nodeId,
      payload: payload,
      signatureHex: tampered,
    );
    expect(ok, isFalse);
  });

  test('rejects the wrong public key', () async {
    final a = await NodeIdentity.generate();
    final b = await NodeIdentity.generate();
    final signature = await a.signUtf8('hello');
    final ok = await NodeIdentity.verifyUtf8(
      publicKeyHex: b.nodeId,
      payload: 'hello',
      signatureHex: signature,
    );
    expect(ok, isFalse);
  });

  test('fromSeed rejects a short seed', () async {
    expect(
      () => NodeIdentity.fromSeed(Uint8List(16)),
      throwsFormatException,
    );
  });
}

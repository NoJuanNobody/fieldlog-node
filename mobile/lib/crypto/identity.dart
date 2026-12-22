import 'dart:convert';
import 'dart:math';
import 'dart:typed_data';

import 'package:cryptography/cryptography.dart';

import 'hex_codec.dart';

/// Ed25519 device identity compatible with fieldlog-node `NodeIdentity`.
class NodeIdentity {
  NodeIdentity._(this._keyPair, this._publicKeyBytes, this.seed);

  final SimpleKeyPair _keyPair;
  final Uint8List _publicKeyBytes;

  /// 32-byte Ed25519 seed.
  final Uint8List seed;

  static final Ed25519 _algorithm = Ed25519();

  static Future<NodeIdentity> generate() async {
    final seed = Uint8List(32);
    final random = Random.secure();
    for (var i = 0; i < seed.length; i++) {
      seed[i] = random.nextInt(256);
    }
    return fromSeed(seed);
  }

  static Future<NodeIdentity> fromSeedHex(String seedHex) {
    final bytes = hexDecode(seedHex);
    if (bytes.length != 32) {
      throw FormatException('identity seed must be 32 bytes');
    }
    return fromSeed(bytes);
  }

  static Future<NodeIdentity> fromSeed(List<int> seed) async {
    if (seed.length != 32) {
      throw FormatException('identity seed must be 32 bytes');
    }
    final seedBytes = Uint8List.fromList(seed);
    final keyPair = await _algorithm.newKeyPairFromSeed(seedBytes);
    final publicKey = await keyPair.extractPublicKey();
    return NodeIdentity._(
      keyPair,
      Uint8List.fromList(publicKey.bytes),
      seedBytes,
    );
  }

  /// Hex-encoded 32-byte public key. This is the decentralized node ID.
  String get nodeId => hexEncode(_publicKeyBytes);

  String get seedHex => hexEncode(seed);

  /// Sign bytes and return a hex-encoded 64-byte Ed25519 signature.
  Future<String> signHex(List<int> payload) async {
    final signature = await _algorithm.sign(payload, keyPair: _keyPair);
    return hexEncode(signature.bytes);
  }

  Future<String> signUtf8(String payload) => signHex(utf8.encode(payload));

  static Future<bool> verifyHex({
    required String publicKeyHex,
    required List<int> payload,
    required String signatureHex,
  }) async {
    try {
      final publicKeyBytes = hexDecode(publicKeyHex);
      final signatureBytes = hexDecode(signatureHex);
      if (publicKeyBytes.length != 32 || signatureBytes.length != 64) {
        return false;
      }
      final publicKey = SimplePublicKey(
        publicKeyBytes,
        type: KeyPairType.ed25519,
      );
      return await _algorithm.verify(
        payload,
        signature: Signature(signatureBytes, publicKey: publicKey),
      );
    } catch (_) {
      return false;
    }
  }

  static Future<bool> verifyUtf8({
    required String publicKeyHex,
    required String payload,
    required String signatureHex,
  }) {
    return verifyHex(
      publicKeyHex: publicKeyHex,
      payload: utf8.encode(payload),
      signatureHex: signatureHex,
    );
  }
}

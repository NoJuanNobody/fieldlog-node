import 'dart:io';

import 'package:flutter_secure_storage/flutter_secure_storage.dart';
import 'package:path/path.dart' as p;

import '../crypto/identity.dart';

/// Loads or creates the device Ed25519 identity.
/// Prefers the platform keystore, then an app-private key file.
class IdentityStore {
  IdentityStore({
    FlutterSecureStorage? secureStorage,
    required this.fallbackDir,
  }) : _secureStorage = secureStorage ?? const FlutterSecureStorage();

  static const _seedKey = 'fieldlog_identity_seed';

  final FlutterSecureStorage _secureStorage;
  final Directory fallbackDir;

  File get _fallbackFile => File(p.join(fallbackDir.path, 'identity.key'));

  Future<NodeIdentity> loadOrCreate() async {
    final existing = await _readSeed();
    if (existing != null && existing.trim().isNotEmpty) {
      return NodeIdentity.fromSeedHex(existing.trim());
    }
    final identity = await NodeIdentity.generate();
    await _writeSeed(identity.seedHex);
    return identity;
  }

  Future<String?> _readSeed() async {
    try {
      final secure = await _secureStorage.read(key: _seedKey);
      if (secure != null && secure.isNotEmpty) return secure;
    } catch (_) {
      // Fall through to the app-private key file.
    }
    if (await _fallbackFile.exists()) {
      return _fallbackFile.readAsString();
    }
    return null;
  }

  Future<void> _writeSeed(String seedHex) async {
    var storedSecurely = false;
    try {
      await _secureStorage.write(key: _seedKey, value: seedHex);
      storedSecurely = true;
    } catch (_) {
      storedSecurely = false;
    }
    if (storedSecurely) {
      if (await _fallbackFile.exists()) {
        await _fallbackFile.delete();
      }
      return;
    }
    await fallbackDir.create(recursive: true);
    await _fallbackFile.writeAsString(seedHex, flush: true);
  }
}

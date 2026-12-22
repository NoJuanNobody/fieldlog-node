import 'dart:async';
import 'dart:io';

import 'package:connectivity_plus/connectivity_plus.dart';
import 'package:flutter/foundation.dart';
import 'package:path/path.dart' as p;

import '../crypto/identity.dart';
import '../models/entry_manifest.dart';
import '../settings/app_settings.dart';
import '../settings/settings_repository.dart';
import '../storage/cas_store.dart';
import '../sync/fieldlog_client.dart';
import '../sync/sync_engine.dart';
import '../voice/voice_companion.dart';

class AppController extends ChangeNotifier {
  AppController({
    required this.identity,
    required this.store,
    required this.settingsRepository,
    required this.syncEngine,
    VoiceCompanion? voice,
    this.connectivity,
  }) : voice = voice ?? VoiceCompanion();

  final NodeIdentity identity;
  final CasStore store;
  final SettingsRepository settingsRepository;
  final SyncEngine syncEngine;
  final VoiceCompanion voice;
  final Connectivity? connectivity;

  AppSettings settings = AppSettings();
  List<EntryManifest> entries = const [];
  List<EntryManifest> recovered = const [];
  String syncLabel = 'offline';
  String? lastError;
  bool ready = false;
  Timer? _syncTimer;
  StreamSubscription<List<ConnectivityResult>>? _connectivitySub;

  String get nodeId => identity.nodeId;
  String get shortNodeId =>
      nodeId.length <= 10 ? nodeId : '${nodeId.substring(0, 6)}…${nodeId.substring(nodeId.length - 4)}';

  Future<void> bootstrap({
    bool enableBackgroundSync = true,
    bool prepareVoice = true,
  }) async {
    settings = await settingsRepository.load();
    await syncEngine.load();
    recovered = await store.recoverInterruptedRecordings();
    await refreshEntries();
    if (prepareVoice) {
      try {
        await voice.prepare();
      } catch (_) {}
    }
    ready = true;
    if (enableBackgroundSync) {
      _syncTimer = Timer.periodic(const Duration(seconds: 45), (_) {
        unawaited(maybeAutoSync());
      });
      _connectivitySub = (connectivity ?? Connectivity()).onConnectivityChanged.listen((_) {
        unawaited(maybeAutoSync());
      });
      unawaited(maybeAutoSync());
    }
    notifyListeners();
  }

  Future<void> refreshEntries() async {
    entries = await store.listEntries();
    notifyListeners();
  }

  Future<void> saveSettings(AppSettings next) async {
    settings = next;
    await settingsRepository.save(next);
    notifyListeners();
    unawaited(maybeAutoSync());
  }

  Future<NodeInfo> testNode() async {
    if (!settings.hasNode) {
      throw StateError('Set a fieldlog-node URL first');
    }
    final client = FieldLogClient(
      baseUrl: settings.normalizedNodeBaseUrl,
      token: settings.nodeToken,
    );
    try {
      final info = await client.getNodeInfo();
      syncLabel = 'paired';
      notifyListeners();
      return info;
    } finally {
      client.close();
    }
  }

  Future<bool> _syncAllowed() async {
    if (!settings.hasNode) return false;
    try {
      final results = await (connectivity ?? Connectivity()).checkConnectivity();
      if (results.contains(ConnectivityResult.none)) return false;
      if (settings.wifiOnlySync &&
          !results.contains(ConnectivityResult.wifi) &&
          !results.contains(ConnectivityResult.ethernet)) {
        return false;
      }
      return true;
    } catch (_) {
      // If the platform cannot report connectivity, still allow a sync attempt.
      return true;
    }
  }

  Future<void> maybeAutoSync() async {
    if (!settings.autoSync) return;
    if (!await _syncAllowed()) {
      syncLabel = settings.hasNode ? 'waiting' : 'offline';
      notifyListeners();
      return;
    }
    await syncNow();
  }

  Future<void> syncNow() async {
    if (!settings.hasNode) {
      syncLabel = 'offline';
      notifyListeners();
      return;
    }
    if (settings.wifiOnlySync && !await _syncAllowed()) {
      syncLabel = 'wifi-wait';
      notifyListeners();
      return;
    }
    syncLabel = 'syncing';
    notifyListeners();
    try {
      await syncEngine.syncOnce();
      await refreshEntries();
      syncLabel = 'synced';
      lastError = null;
    } catch (error) {
      syncLabel = 'error';
      lastError = error.toString();
    }
    notifyListeners();
  }

  String entrySyncStatus(EntryManifest entry) => syncEngine.statusFor(entry);

  Future<void> finalizeRecovered(String entryId) async {
    await store.finalizeEntry(entryId);
    recovered = recovered.where((entry) => entry.entryId != entryId).toList();
    await refreshEntries();
    unawaited(maybeAutoSync());
  }

  Future<void> discardRecovered(String entryId) async {
    await store.deleteEntry(entryId);
    recovered = recovered.where((entry) => entry.entryId != entryId).toList();
    await refreshEntries();
  }

  Future<void> onEntryFinalized() async {
    recovered = const [];
    await refreshEntries();
    unawaited(maybeAutoSync());
  }

  @override
  void dispose() {
    _syncTimer?.cancel();
    _connectivitySub?.cancel();
    unawaited(voice.dispose());
    super.dispose();
  }
}

Future<Directory> ensureDataDir(Directory documents) async {
  final dir = Directory(p.join(documents.path, 'fieldlog'));
  await dir.create(recursive: true);
  return dir;
}
